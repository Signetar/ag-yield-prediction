# Weekly US Corn Yield Forecasting — Model 1

Point-in-time probabilistic forecasting of county-level US corn grain yields (in **bushels per acre**, bu/acre) issued every Monday from May through October (ISO weeks 18–42).

> **Who this README is for:** This guide is written for collaborators with a **mathematics, statistics, or quantitative background** who may be new to agronomy, satellite remote sensing, or agricultural data pipelines. Every domain concept is translated into its underlying statistical or physical structure, illustrated with plots exported directly from the interactive notebook ([`notebooks/explore_model1.ipynb`](notebooks/explore_model1.ipynb)).

---

## Contents

1. [The Forecasting Problem (Mathematical Setup)](#1-the-forecasting-problem-mathematical-setup)
2. [How Model 1 Works (5 Core Ideas)](#2-how-model-1-works-5-core-ideas)
   - [Step 1 — Robust Hierarchical Detrending](#step-1--robust-hierarchical-detrending)
   - [Step 2 — Agronomic & Satellite Signals as County-Week Anomalies](#step-2--agronomic--satellite-signals-as-county-week-anomalies)
   - [Step 3 — Stage-Localized Models & Empirical-Bayes Shrinkage](#step-3--stage-localized-models--empirical-bayes-shrinkage)
   - [Step 4 — Conformalized Uncertainty Bands (P10–P90)](#step-4--conformalized-uncertainty-bands-p10p90)
   - [Step 5 — Strict Point-in-Time Filtration (No Future Leakage)](#step-5--strict-point-in-time-filtration-no-future-leakage)
3. [Visual Walkthrough (Story County Backtest, 2005–2024)](#3-visual-walkthrough-story-county-backtest-20052024)
4. [Backtest Results & Statistical Verification](#4-backtest-results--statistical-verification)
5. [Quickstart & Running the Pipeline](#5-quickstart--running-the-pipeline)
6. [Repository Structure & Technical Reference](#6-repository-structure--technical-reference)

---

## 1. The Forecasting Problem (Mathematical Setup)

In US row-crop agriculture, corn is planted in May, pollinates (*silks*) in July, fills kernels in August, and is harvested in October. However, official county-level yield outcomes $Y_{c,y}$ (measured in **bu/acre** for county $c$ in harvest year $y$) are only published by the USDA early the following calendar year.

For each county $c$, year $y$, and forecast Monday $t_{y,w}$ at 00:00 UTC across ISO weeks $w \in \{18, 19, \dots, 42\}$, let $\mathcal{F}_{c,y,w}$ denote the **information filtration** containing only weather, satellite, crop-progress, and historical harvest records published on or before $t_{y,w}$. Our objective is to estimate the conditional quantiles

$$
\hat{Q}_{\tau}\!\left(Y_{c,y} \mid \mathcal{F}_{c,y,w}\right), \qquad \tau \in \{0.10,\; 0.50,\; 0.90\},
$$

strictly **out-of-sample** (all parameters for year $y$ are fitted exclusively on earlier seasons $y' < y$ whose yields were known prior to week 18 of year $y$).

**What makes this problem statistically interesting?**
- **Low effective sample size ($N_{\text{years}}$):** Even though we issue 25 weekly forecasts per county-year, there is only **one** scalar harvest $Y_{c,y}$ per county per year. Nearby counties also experience the same regional weather systems, so naive row-level training or evaluation severely overcounts degrees of freedom.
- **Non-stationarity:** Seed genetics and farming practices create a secular upward yield drift of roughly $+1.5$ to $+2.0$ bu/acre per year.
- **Horizon-dependent signal-to-noise ratio:** May rainfall says almost nothing about final harvest compared to July heat waves or August canopy vigor. An unconstrained machine-learning model will happily overfit spring noise unless explicitly regularized toward a baseline.

---

## 2. How Model 1 Works (5 Core Ideas)

### Step 1 — Robust Hierarchical Detrending

Predicting raw yields $Y_{c,y}$ mixes two different processes: slow multi-decade technological progress and fast annual weather shocks. Worse, ordinary least squares (OLS) trend lines suffer heavy **endpoint leverage**—a single severe drought near the end of a training window (such as 2012) can bend an OLS trend downward by tens of bushels per acre.

Inside every walk-forward fold for test year $y$, Model 1 estimates a county’s pre-season technology trend $T_{c,y}$ using only prior known yields via a **penalized 1D Huber M-estimator** ($\epsilon = 1.35$, MAD scale $\hat{\sigma}$, $\ell_2$ slope penalty $\alpha = 10$) solved by iteratively reweighted least squares (IRLS), subject to a non-negative technology slope constraint ($\beta_1 \ge 0$):

$$
(\hat{\beta}_0, \hat{\beta}_1) = \arg\min_{\beta_0,\; \beta_1 \ge 0} \sum_{i} \rho_{\text{Huber}}\!\left(\frac{y_i - (\beta_0 + \beta_1 \tilde{t}_i)}{\hat{\sigma}}\right) + \frac{\alpha}{2}\beta_1^2.
$$

When multiple counties are present (e.g., the 15-county Corn Belt panel), each county’s local slope shrinks toward the pooled regional Huber slope via **empirical-Bayes pooling**:

$$
\hat{\beta}_{1,c} = w_c \hat{\beta}_{1,c}^{\text{local}} + (1 - w_c)\hat{\beta}_1^{\text{regional}}, \qquad w_c = \frac{n_c}{n_c + 10}.
$$

Rather than modeling $Y_{c,y}$ directly, every predictive model targets the dimensionless **percentage deviation from trend**:

$$
d_{c,y} = 100 \cdot \left(\frac{Y_{c,y}}{\hat{T}_{c,y}} - 1\right),
$$

and maps predicted quantile deviations back to bushels per acre via $\hat{Y}_{c,y,w}^{(\tau)} = \max\!\left(0,\; \hat{T}_{c,y}(1 + \hat{d}_{c,y,w}^{(\tau)}/100)\right)$.

![Historical robust trend vs. weather departures and stage-by-stage weather weight and uncertainty](docs/figures/01_trend_and_stages.png)

*Figure 1 (left): Story County’s strictly out-of-sample robust trend (dashed brown) versus final USDA harvests (green above trend, red below trend). Notice how the Huber trend resists the 2012 drought and 2020 derecho/drought shocks. (right): Across the 5 crop stages in the latest (2024) fold, the model holds at `Trend only` (0% weather weight) during early spring/summer in the coarse monthly-station backtest, then activates weather weight (`45% → 90%`) once summer heat and moisture totals resolve, narrowing the `P10`–`P90` uncertainty range.*

---

### Step 2 — Agronomic & Satellite Signals as County-Week Anomalies

Raw cumulative features confound calendar time and geography: $200\text{ mm}$ of rain signals wet planting delays in May, yet severe drought if that is all a county has received by August.

Inside each training fold, every continuous feature $x_{c,y,w}^{(j)}$ is standardized against that county’s own historical mean and standard deviation for week $w$ (falling back to cross-county week moments when county history is short), clipped to $[-4, 4]$, with missing values imputed to $0$ (county-week normal):

$$
z_{c,y,w}^{(j)} = \operatorname{clip}\!\left(\frac{x_{c,y,w}^{(j)} - \hat{\mu}_{c,w}^{(j)}}{\hat{\sigma}_{c,w}^{(j)}},\; -4,\; 4\right).
$$

Because corn yield exhibits an **inverted-U response** to water (both droughts and spring floods damage crops), every precipitation anomaly $z^{\text{precip}}$ is paired with a quadratic term $(z^{\text{precip}})^2$.

For collaborators new to agricultural physics and remote sensing, here is what the pipeline’s measurements represent:

| Signal family | Feature(s) | Physical / Mathematical Meaning |
| --- | --- | --- |
| **Thermal accumulation** | `gdd_cum` | **Growing Degree Days:** $\sum \left(\frac{\operatorname{clip}(T_{\min},10,30) + \operatorname{clip}(T_{\max},10,30)}{2} - 10\right)$ (°C); measures useful heat driving plant development. |
| **Heat stress** | `heat_days`, `edd_30c`, `edd_repro_30c`, `tmin_warm_nights` | Days with $T_{\max} > 30\,^\circ\text{C}$, **Extreme Degree Days** $\sum (T_{\max} - 30)_+$ (especially during July–August pollination), and warm nights ($T_{\min} > 20\,^\circ\text{C}$) that accelerate nighttime respiration. |
| **Atmospheric water demand** | `vpd_mean_kpa`, `vpd_14d_kpa`, `dry_spell_days`, `vpd_dry_spell` | **Vapor Pressure Deficit (VPD, kPa):** difference between saturated and actual air moisture—higher VPD pulls water out of leaves faster. `vpd_dry_spell` multiplies mean VPD *during the active rainless stretch* by consecutive dry days. |
| **Moisture timing** | `precip_cum_mm`, `precip_spring_mm`, `precip_repro_mm`, `precip_14d_mm` | Separates excess spring wetness (Apr–May) from reproductive moisture (Jun 15–Aug 15) and recent 14-day rain. |
| **Satellite canopy optics** | `ndvi_mean` (`p10`, `p90`), `ndvi_change_14d`, `evi_mean`, `nirv_mean`, `lswi_mean` | Cloud-masked MODIS 250 m reflectance indices: **NDVI** $= \frac{\text{NIR}-\text{Red}}{\text{NIR}+\text{Red}}$ (greenness), **EVI** (enhanced index resisting high-biomass saturation), **NIRv** $= \text{NDVI}\cdot\text{NIR}$ (canopy photosynthetic proxy), and **LSWI** $= \frac{\text{NIR}-\text{MIR}}{\text{NIR}+\text{MIR}}$ (leaf water content). `ndvi_change_14d` is normalized by elapsed composite days (`NaN` if no new scene arrived). |
| **Cropland purity** | Strictly lagged USDA **CDL** mask | Uses only prior-year ($< y$) 30 m crop-type maps to restrict both MODIS pixels and PRISM weather averages to active row crops, excluding urban areas, lakes, and forests. |
| **Official crop surveys** | `pct_planted`, `pct_silking`, `pct_good_excellent` | Optional weekly state-level USDA Crop Progress & Condition reports (published Monday 21:00 UTC). |

> **Note on the two data modes:** The **full pipeline** ingests daily 4 km PRISM grids, MODIS/Sentinel-2 satellite indices, CDL masks, and USDA Crop Progress across up to 15 Corn Belt counties (`--corn-belt`). To make the repository runnable offline with zero API keys, the bundled **Ames station backtest** uses Story County yields and completed-month rainfall/temperature from a single weather station (`AMES-8-WSW`), running through the exact same detrending, normalization, stage-shrinkage, and conformal calibration engine.

---

### Step 3 — Stage-Localized Models & Empirical-Bayes Shrinkage

Corn physiology changes qualitatively over the summer. Instead of fitting one global model across weeks 18–42, Model 1 partitions the season into **5 agronomic stages** $s \in \{0,\dots,4\}$:

$$
\text{Planting (18–22)}, \quad \text{Vegetative (23–26)}, \quad \text{Silking (27–31)}, \quad \text{Grain Fill (32–36)}, \quad \text{Maturity (37–42)}.
$$

For each stage with midpoint $\bar{w}_s$, training observations within horizon radius $|w - \bar{w}_s| \le 6$ receive smooth Gaussian kernel weights

$$
K_s(w) = \exp\!\left(-\frac{(w - \bar{w}_s)^2}{2 h^2}\right), \qquad h = 3.0,
$$

normalized within every `(county, year)` so each independent harvest contributes **identical total weight** regardless of how many weekly observations exist.

Model 1 benchmarks three families on identical inputs:
1. **Robust Trend** ($\hat{d} \equiv 0$): pure technology baseline.
2. **Ridge Regression** ($\ell_2$-penalized linear model on standardized anomalies + quadratic rain): captures smooth linear/quadratic moisture effects.
3. **Quantile LightGBM** (gradient-boosted decision trees with capacity—`num_leaves`, `max_depth`, `min_child_samples`, `reg_lambda`, `n_estimators`—scaled to *independent county-years*, not weekly row counts): captures nonlinear interactions such as extreme heat compounding low moisture.

To prevent early-season overfitting, an **inner year-blocked cross-validation** (refitting the Huber trend inside each inner fold so residuals honestly include trend-extrapolation error) estimates an optimal **empirical-Bayes shrinkage factor** $\lambda_s \in [0, 1]$ for each stage:

$$
\lambda_s = \operatorname{clip}\!\left(\frac{\langle \hat{d}_s^{\text{oof}},\; d^{\text{loyo}} \rangle}{\|\hat{d}_s^{\text{oof}}\|_2^2 + \varepsilon},\; 0,\; 1\right).
$$

If raw ML predictions $\hat{d}_s^{\text{oof}}$ show no positive out-of-fold correlation with true yield deviations $d^{\text{loyo}}$, then $\lambda_s = 0$ and the stage automatically collapses onto the robust trend rather than amplifying noise.

---

### Step 4 — Conformalized Uncertainty Bands (P10–P90)

Raw tree quantiles systematically under-cover on finite samples (before refactoring, the flat LightGBM P10–P90 band covered only `50.6%` of Story County harvests instead of the nominal `80%`).

Model 1 applies **asymmetric Conformalized Quantile Regression (CQR)** to the inner year-blocked out-of-fold residuals:

$$
E_i^{-} = \lambda_s \hat{q}_{0.10}(x_i) - d_i^{\text{loyo}}, \qquad E_i^{+} = d_i^{\text{loyo}} - \lambda_s \hat{q}_{0.90}(x_i).
$$

Crucially, the finite-sample conformal quantile level $\ell = \min\!\left(1,\, 0.90 \cdot \frac{n_{\text{eff}} + 1}{n_{\text{eff}}}\right)$ uses the count of **independent years** $n_{\text{eff}} = n_{\text{years}}$ (blended smoothly with a Student-$t$ predictive quantile when $n_{\text{years}} < 10$), so spatial correlation across Corn Belt counties cannot cause under-coverage. The calibrated lower and upper deviations are then

$$
\hat{C}_{0.10}(x) = \lambda_s \hat{q}_{0.10}(x) - \hat{Q}_{0.90}(E^{-}), \qquad \hat{C}_{0.90}(x) = \lambda_s \hat{q}_{0.90}(x) + \hat{Q}_{0.90}(E^{+}),
$$

sorted into monotone yield order after mapping back to bu/acre.

---

### Step 5 — Strict Point-in-Time Filtration (No Future Leakage)

Public Earth-observation archives routinely overwrite historical files (PRISM replaces provisional grids with stable grids ~6 months later; MODIS Collection 6.1 reprocessed 2000–2020 granules in 2020–2022; USDA NASS updates `load_time` on 5-year Census revisions). Naive filtering on archive overwrite timestamps discards decades of history, whereas ignoring timestamps leaks future data.

Model 1 resolves this cleanly via two explicit modes (`--availability-mode`):
- **`operational` (default):** Enforces realistic physical publication lags relative to observation dates (`PRISM +42h` UTC so Saturday weather is ready by Monday 00:00 UTC; `MODIS +3d` post-composite end; `NASS Crop Progress +45h`; annual yields capped at March 15 of $y + 1$), while always honoring true `available_at` timestamps on any user-archived real-time vintage files (`*_vintages.parquet`).
- **`strict`:** Filters exclusively on recorded archive revision timestamps.

Weather windows also require $\ge 90\%$ daily completeness (`observed_window`), scaling minor 1-day sensor gaps proportionally while returning `NaN` on genuine outages.

---

## 3. Visual Walkthrough (Story County Backtest, 2005–2024)

The figures below are generated directly from [`notebooks/explore_model1.ipynb`](notebooks/explore_model1.ipynb) on the bundled offline Story County dataset.

### Contrasting Seasons Side by Side (2012 Drought vs. 2023 Strong Harvest)

Comparing two opposite seasons on the same vertical axis shows how Model 1 remains anchored near the pre-season trend while early-season monthly signal is weak, then shifts in the right direction once summer weather resolves—keeping both recorded harvests cleanly inside the calibrated `P10`–`P90` envelope.

![Contrasting Story County seasons: 2012 drought vs 2023 strong harvest](docs/figures/02_contrasting_seasons.png)

### Point-in-Time Inputs vs. County Climatology (2012, Week 38)

Every weather curve is plotted against that county’s **historical interquartile range** (25th–75th percentile across other seasons), with a vertical cutoff marking the selected Monday (`Future (hidden)` shaded on the right). In 2012, cumulative rainfall sits well below the 25th percentile from July onward while July mean daily highs spike above $33\,^\circ\text{C}$.

![2012 Week 38 rainfall and temperature vs county historical normal](docs/figures/03_inputs_2012_wk38.png)

### Weekly Forecast Trajectory & Top LightGBM Split Drivers

Each weekly trajectory stays synced to the selected week and displays the active stage’s **relative tree split gain** (`feature_importance(importance_type="gain")`). In Maturity (Weeks 37–42), **quadratic summer and spring rainfall extremes** (`precip_summer_mm_z_sq`, `precip_spring_mm_z_sq`) dominate split gain—empirically confirming the inverted-U moisture response—while stages with $\lambda_s = 0$ explicitly report that they are held at the robust county trend.

![2012 weekly yield forecast trajectory and top LightGBM drivers](docs/figures/04_trajectory_and_drivers.png)

### Observational Model Sensitivity (“What-If” Explorer)

In the interactive notebook, sliders perturb weather (and satellite vegetation / heat days in full pipeline mode) for the selected week, shifting correlated sub-seasonal inputs together to avoid internal contradictions.

> **Mathematical caveat:** This visual shows the fitted function’s *ceteris paribus* observational response $x \mapsto \hat{Q}_\tau(x + \Delta)$, **not** a structural causal intervention—in physical reality, rainfall, VPD, heat stress, and canopy greenness co-vary. Because LightGBM uses shallow decision trees, responses move in discrete steps when a split threshold is crossed.

Below is an example from the **latest trained fold (2024)** evaluated on the dry **2012 Week 38** inputs when cumulative/summer rainfall is shifted by **`+50%`** (`373 → 560 mm`): the median forecast climbs by **`+16.8 bu/acre`** (`161.0 → 177.9`), moving from well below trend to slightly above it, and the entire `P10`–`P90` range shifts upward (`133–193 → 155–201`).

![Observational sensitivity explorer for 2012 Week 38 with +50% rainfall shift](docs/figures/05_sensitivity_explorer.png)

---

## 4. Backtest Results & Statistical Verification

All scores below are strictly out-of-sample across **486 held-out county-weeks** spanning **20 Story County harvests (2005–2024)** on the bundled single-station monthly backtest.

### Evaluation Metrics Explained
- **RMSE Skill vs. Robust Trend:** $S = 100 \cdot \left(1 - \frac{\text{RMSE}_{\text{model}}}{\text{RMSE}_{\text{trend}}}\right)$ (positive favors the model).
- **90% Year-Clustered Skill CI:** Non-parametric block bootstrap resampling **whole harvest years** (400 replicates) so correlated weeks and neighboring counties within a season are never treated as independent draws.
- **Pinball (Check) Loss:** Proper scoring rule for quantile $\tau \in (0, 1)$, defined as $\rho_\tau(u) = u(\tau - \mathbf{1}_{u < 0})$ where $u = y - \hat{q}_\tau$, benchmarked against a strictly out-of-fold **climatological trend-quantile baseline** (historical residuals around the robust trend).

### Point Forecast Summary (Story County Ames-Station Backtest)

| Period | Forecasts (Harvests) | Model | MAE (bu/ac) | RMSE (bu/ac) | Bias | RMSE Skill (%) | 90% Year-Clustered CI |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| **All weeks** | 486 (20) | **LightGBM median** | **17.33** | **20.66** | -0.52 | **+0.73%** | `[-4.0%, +3.0%]` |
| | | Ridge | 17.79 | 21.13 | -0.70 | -1.52% | `[-7.5%, +1.4%]` |
| | | Robust trend | 17.39 | 20.81 | -0.12 | 0.00% | baseline |
| **July–August** | 178 (20) | **LightGBM median** | 17.51 | 20.88 | -0.29 | -0.46% | `[-2.0%, +0.4%]` |
| | | Ridge | 17.57 | 20.96 | -0.31 | -0.82% | `[-2.0%, -0.2%]` |
| | | Robust trend | 17.37 | 20.79 | -0.17 | 0.00% | baseline |
| **Week 40 (Maturity)** | 20 (20) | **LightGBM median** | **16.86** | **19.75** | -1.77 | **+5.02%** | `[-12.7%, +15.3%]` |
| | | Ridge | 18.71 | 21.75 | -2.36 | -4.57% | `[-25.9%, +8.0%]` |
| | | Robust trend | 17.36 | 20.79 | -0.01 | 0.00% | baseline |
| **2012 drought** | 24 (1) | **LightGBM median** | **14.92** | **15.03** | +14.92 | **+5.68%** | `n < 5 yrs` |
| | | Robust trend | 15.93 | 15.93 | +15.93 | 0.00% | baseline |
| **2019 wet spring** | 24 (1) | **LightGBM median** | **0.97** | **1.14** | -0.23 | **+19.19%** | `n < 5 yrs` |
| | | Robust trend | 1.41 | 1.41 | -1.41 | 0.00% | baseline |

![Out-of-sample RMSE and MAE by week across the growing season](docs/figures/06_accuracy_by_week.png)

*Figure 6: Out-of-sample RMSE and MAE from May through October. Stage shrinkage prevents early-season overfitting (keeping LightGBM tightly aligned with the robust trend through summer when monthly station totals carry little early signal), then improves over both Trend and Ridge once full summer weather arrives in Maturity (Weeks 37–42). Notice how the wide bootstrap CI on `n = 20` single-county years directly motivates pooling across the 15-county Corn Belt panel in the full pipeline.*

### Probabilistic Calibration (Conformal P10–P90 Band)

Across all 486 held-out forecasts, **393 harvests (`80.9%`)** fell inside the `P10`–`P90` interval (target `80.0%`), with a mean interval width of **`48.8 bu/acre`**.

| Quantile | Target (%) | Harvest $\le$ Quantile (%) | Pinball Loss (bu/ac) | Climatology Pinball | Pinball Skill (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **P10** | 10.0 | 13.99 | **4.42** | 4.78 | **+7.57%** |
| **P50** | 50.0 | 47.12 | **8.67** | 8.69 | **+0.32%** |
| **P90** | 90.0 | 94.86 | 3.31 | 3.29 | -0.75% |

![Empirical coverage reliability and P10-P90 width across the season](docs/figures/07_calibration_coverage.png)

*Figure 7: Left — empirical `P10`–`P90` coverage stays consistently inside the 70–90% zone around the 80% nominal target across every crop stage (up from `50.6%` prior to CQR calibration). Right — mean `P10`–`P90` width compared against the historical climatology band.*

### Season-by-Season Predicted vs. Recorded Harvest (Week 40)

![Week 40 predicted median and P10-P90 ranges vs recorded USDA harvests](docs/figures/08_scatter_week40.png)

*Figure 8: Each dot represents one Story County harvest at Week 40 (Maturity), with vertical whiskers showing its calibrated `P10`–`P90` interval. Whiskers crossing the dashed diagonal indicate harvests captured inside the forecast band.*

---

## 5. Quickstart & Running the Pipeline

### Requirements
- Python **3.11** (or 3.12) and [`uv`](https://docs.astral.sh/uv/)
- On macOS, install OpenMP (`brew install libomp`) if LightGBM reports a missing `libomp.dylib`

### 1. Explore the Interactive Notebook Offline (Zero API Keys)

```sh
make setup
source .venv/bin/activate
make check
jupyter lab notebooks/explore_model1.ipynb
```

Open [`notebooks/explore_model1.ipynb`](notebooks/explore_model1.ipynb) and choose **Run All Cells**. With no local `data/predictions.parquet`, it automatically opens the bundled Story County Ames-station backtest.

### 2. Run the Full Satellite + Gridded Weather Pipeline

Request a free [USDA NASS Quick Stats API key](https://quickstats.nass.usda.gov/api), copy `.env.example` to `.env`, and set `NASS_API_KEY`.

**Default single county (Story County, Iowa — FIPS `19169`, 2005–2024):**

```sh
python src/ingest.py
python src/features.py
python src/train.py
make check
```

**15-county Corn Belt panel (IA, IL, NE, MN, IN) for cross-sectional spatial pooling:**

```sh
python src/ingest.py --corn-belt
python src/features.py --corn-belt
python src/train.py
```

- Pass `--availability-mode strict` to `src/features.py` and `src/train.py` to filter strictly on archive overwrite timestamps instead of operational latencies.
- To include user-archived real-time snapshots, place `weather_vintages.parquet` or `satellite_vintages.parquet` (each containing UTC `available_at` timestamps) under `data/cache/observations/<fips>/<year>/`.
- To rebuild the bundled station backtest archive from the CSVs under `notebooks/example/`, run `python notebooks/example_data.py`.

---

## 6. Repository Structure & Technical Reference

```text
.
├── README.md                          # Mathematical overview, visuals, and usage guide
├── THEORETICAL_CHANGES.md             # Concise changelog of statistical & agronomic design upgrades
├── spec.md                            # Original Model 1 specification
├── Makefile                           # make setup / make check
├── pyproject.toml                     # Pinned Python dependencies & pytest config
├── docs/figures/                      # Exported high-resolution visualizations from the notebook
├── src/
│   ├── ingest.py                      # Cached downloads: NASS yields/progress, PRISM, MODIS, CDL, Sentinel-2
│   ├── features.py                    # Monday 00:00 UTC filtration, cropland masking, weather & optical features
│   └── train.py                       # Huber detrending, anomaly normalization, 5-stage shrinkage & CQR
├── notebooks/
│   ├── explore_model1.ipynb           # Interactive visual demo & sensitivity explorer
│   ├── example_data.py                # Loader/rebuilder for the offline Story County backtest
│   └── example/                       # Bundled Story County yields, Ames monthly weather & saved folds
└── tests/
    └── test_leakage.py                # 7 automated tests: cache reuse, leakage, cutoffs, CQR & live notebook
```

### Data Attribution & Credits
- **Gridded weather:** PRISM Climate Group, Oregon State University ([PRISM FAQ](https://prism.oregonstate.edu/faq/)).
- **Satellite imagery & crop masks:** MODIS (`MOD13Q1/MYD13Q1` Collection 6.1, [DOI](https://doi.org/10.5067/MODIS/MOD13Q1.061)), Sentinel-2 L2A, and USDA Cropland Data Layer streamed via Microsoft Planetary Computer.
- **Yields & crop progress:** USDA NASS Quick Stats API (this product uses the NASS API but is not endorsed or certified by NASS).
- **Bundled Ames station records:** [Iowa Environmental Mesonet rainfall](https://mesonet.agron.iastate.edu/climodat/index.phtml?network=IACLIMATE&report=17&station=IA0200) · [IEM mean temperature](https://mesonet.agron.iastate.edu/climodat/index.phtml?network=IACLIMATE&report=16&station=IA0200) · [NOAA GHCN-Daily highs](https://www.ncei.noaa.gov/pub/data/ghcn/daily/all/USC00130200.dly) · [Story County yields](https://www.argenfields.com/us-farmland-data/iowa/story-county) · [Iowa State Extension](https://www.extension.iastate.edu/agdm/crops/pdf/a1-12.pdf).
