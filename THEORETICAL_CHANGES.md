# Theoretical Changes & Rationale

Concise record of the foundational statistical, agronomic, remote-sensing, and data-integrity changes made to Model 1, why each change was necessary, and how it was verified.

---

## 1. Operational Latency vs. Strict Archive Revision Mode
- **Problem:** Public Earth-observation archives overwrite historical files (`PRISM` has no `releaseDate` records before April 2014 and replaces provisional grids with stable grids ~6 months later; `MODIS` Collection 6.1 reprocessed 2000–2020 granules in 2020–2022; `USDA NASS` updates `load_time` on 5-year Census revisions). Filtering historical seasons on archive-overwrite timestamps silently discarded decades of usable training data and created revision-selection bias. Additionally, `complete_prefix()` wiped out an entire season's cumulative weather if a single spring day was missing.
- **Modifications:**
  - `src/ingest.py`: Preserves both archive revision timestamps (`available_at`) and realistic operational publication latencies (`operational_available_at`: PRISM `+42h` UTC so Saturday is ready by Monday 00:00 UTC; MODIS `+3d` post-composite end).
  - `src/features.py`, `src/train.py`: Added `--availability-mode {operational,strict}` (default `operational`). Explicit real-time `*_vintages.parquet` snapshots always honor their recorded `available_at`. NASS yields cap `yield_available_at` at March 15 of `year + 1` in operational mode so Census reloads cannot erase prior seasons.
  - `src/features.py`: Replaced `complete_prefix()` with `observed_window()` requiring `>= 90%` daily coverage per window (scaling small gaps proportionally while still returning `NaN` on true outages).

## 2. Robust Hierarchical In-Fold Detrending
- **Problem:** Unregularized OLS (`np.polyfit`) suffered severe endpoint leverage from extreme droughts/derechos (e.g., Story County's estimated technology trend dropped 36.5 bu/acre between 2007 and 2014). Computing historical training labels recursively from short early windows also injected high trend-estimation noise into early training targets.
- **Modifications (`src/train.py`):**
  - Replaced OLS with a penalized 1D IRLS Huber M-estimator (`_huber_1d`, MAD scale, `epsilon=1.35`, `alpha=10.0`) with a non-negative technology-slope constraint (`slope >= 0`).
  - Added empirical-Bayes regional slope pooling (`fit_panel_trend`) when multiple counties are present, shrinking county slopes toward the cross-county Huber slope (`weight = n / (n + 10)`).
  - Refit the trend strictly inside each walk-forward fold on yields known before season `Y` (`known_before_season`), yielding clean training deviations while keeping test-year trends strictly out-of-sample.

## 3. Agronomic Timing, Remote-Sensing Purity & Panel Normalization
- **Problem:** Pooling raw cumulative features across weeks 18–42 and across heterogeneous counties conflated horizon, geography, and physical stress (200 mm rain is excess planting wetness in May and severe drought in August; whole-county NDVI mixes corn with soybeans, cities, and forests and saturates at high biomass; `vpd_dry_spell` used April-to-date mean VPD; `ndvi_change_14d` reported fake `0.0` for stale composites; Ridge lacked nonlinear moisture terms and imputed missing May rain with all-season medians).
- **Modifications:**
  - `src/ingest.py`, `src/features.py`:
    - Added strictly lagged (`< year`, up to 3 prior seasons) USDA CDL row-crop masking (`cropland_mask`, `cdl_cropland_mask`) applied to both MODIS pixel aggregation and PRISM cropland-weighted means (`prism_county_mean`), plus static county context (`county_lat`, `cropland_pct`).
    - Added MODIS `EVI`, `NIRv` (`NDVI * NIR`), and `LSWI` (`(NIR - MIR) / (NIR + MIR)`) alongside `NDVI`, normalized `ndvi_change_14d` by actual elapsed days (`NaN` when stale), and used area-averaging resampling for Sentinel-2 reflectance chips.
    - Added sub-seasonal and physiological weather features: `precip_spring_mm`, `precip_repro_mm`, `precip_14d_mm`, `edd_30c`, `edd_repro_30c`, `tmin_warm_nights` (`tmin > 20 °C` from June 1), `vpd_14d_kpa`, and active-spell `vpd_dry_spell`.
    - Added optional state-level weekly USDA NASS Corn Progress & Condition ingestion (`pct_planted`, `pct_silking`, `pct_good_excellent`, `+45h` Monday 21:00 UTC latency).
    - Added a verified 15-county Corn Belt panel preset (`--corn-belt` across IA, IL, NE, MN, IN) to enable cross-sectional spatial pooling from the start.
  - `src/train.py`, `notebooks/example_data.py`:
    - Standardized continuous features into county-week z-score anomalies strictly inside each fold (imputing missing anomalies to `0.0` = county-week normal) and appended quadratic precipitation anomaly terms (`precip_*_z_sq`) to capture inverted-U moisture response.
    - Enriched the bundled Ames station backtest (`example_data.py`) with strictly causal sub-seasonal features from completed prior Iowa months.

## 4. Stage-Localized Modeling, Small-Sample Shrinkage & Conformal Calibration
- **Problem:** Training flat 80-tree quantile GBMs on 2–19 single-county harvests pseudoreplicated across 25 weeks memorized individual years (`-16.2%` overall / `-27.6%` July–August RMSE skill on Story County) and severely under-covered (`50.6%` vs. nominal `80%` P10–P90 coverage).
- **Modifications (`src/train.py`):**
  - Replaced the single flat pooled model with 5 agronomic stage-localized models (`STAGES`: Planting `18–22`, Vegetative `23–26`, Silking `27–31`, Grain Fill `32–36`, Maturity `37–42`) using Gaussian horizon kernel weights normalized to equal weight per `(county, year)`.
  - Scaled LightGBM capacity (`num_leaves`, `max_depth`, `min_child_samples`, `reg_lambda`, `n_estimators`) to independent `(county, year)` harvests rather than weekly row counts.
  - Added inner year-blocked CV (refitting trends inside each inner fold so residuals include trend-extrapolation uncertainty) for:
    1. **Empirical-Bayes horizon shrinkage** (`shrink` in `[0, 1]`) toward county trend when early-season or small-sample OOF signal is weak.
    2. **Asymmetric Conformalized Quantile Regression (CQR)** using independent-year degrees of freedom (`n_years`) so spatial correlation across counties does not cause under-coverage.
    3. **Climatological trend-quantile baseline** (`clim_oos`) for probabilistic pinball benchmarking.

## 5. Rigorous Evaluation & Honest Sensitivity Sandbox
- **Problem:** Evaluation lacked year-clustered uncertainty on skill scores and a probabilistic baseline; the notebook sandbox perturbed single correlated inputs off-manifold and framed outputs as causal "what-if" responses using immature historical folds.
- **Modifications (`src/train.py`, `notebooks/explore_model1.ipynb`):**
  - Added `year_clustered_skill_ci()` (90% year-block bootstrap CI) and climatological pinball comparison to both CLI benchmarks and notebook tables.
  - Reframed the notebook sandbox as **Observational model sensitivity**, shifted sub-seasonal sibling variables consistently, displayed stage shrinkage status, and added a **Historical fold vs. Latest trained fold** toggle.

---

## Verification Summary

### Bundled Story County Ames-Station Backtest (2005–2024, `n = 486` forecasts, `20` harvests)

| Metric | Before (Original) | After (Refactored) |
| --- | ---: | ---: |
| All-weeks LightGBM RMSE (bu/acre) | 26.13 | **20.66** |
| All-weeks LightGBM MAE (bu/acre) | 22.17 | **17.33** |
| All-weeks Robust/Linear Trend RMSE | 22.49 | **20.81** |
| July–August LightGBM RMSE (bu/acre) | 28.63 | **20.88** |
| Week 40 LightGBM RMSE / Skill vs. Trend | 23.78 (-5.8%) | **19.75 (+5.0%)** |
| 2019 wet spring LightGBM RMSE | 13.67 | **1.14 (+19.2% skill)** |
| P10–P90 empirical coverage (target 80%) | 50.6% | **80.9%** (Jul–Aug: **80.3%**) |
| Mean P10–P90 interval width (bu/acre) | 51.0 | **48.8** |
| Mean pinball loss (LGBM vs. Climatology) | 7.29 (no baseline) | **5.47 vs. 5.59** (Wk 40: **5.05 vs. 5.58**) |

### Automated Checks (`tests/test_leakage.py`)
All 7 tests pass (`make check`), covering PRISM cache reuse, strict future-yield isolation, Monday cutoffs, live notebook execution, `operational` vs. `strict` availability modes, single-day gap resilience + agronomic feature math + stale NDVI velocity, robust endpoint-drought detrending, and multi-county CQR skill/coverage.
