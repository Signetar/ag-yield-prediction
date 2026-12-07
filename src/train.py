"""Fit each year's corn yield models using earlier harvests with conformal calibration."""

import argparse
from datetime import date
import json
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import t as student_t
from sklearn.linear_model import Ridge

from features import DATA, FEATURE_COLUMNS, STATIC_COLUMNS

INPUTS = ["week", *FEATURE_COLUMNS]
KEY = ["county_fips", "year"]
QUANTILES = (0.10, 0.50, 0.90)
FORECASTS = ["pred_p10_bpa", "pred_p50_bpa", "pred_p90_bpa"]
OUTPUTS = ["as_of_date", "year", "week", "county_fips", "trend_yield_bpa", *FORECASTS,
           "pred_pct_dev", "delta_7d_bpa", "actual_yield_bpa", "valid_sat_pct", "is_oos"]
# Five agronomic growth stages: Planting, Vegetative, Silking/R1, Grain Fill, Maturity.
STAGES = ((18, 22), (23, 26), (27, 31), (32, 36), (37, 42))
HORIZON_BANDWIDTH = 3.0
HORIZON_RADIUS = 6
TREND_SLOPE_PRIOR_YEARS = 10.0
NON_PHYSICAL = {"week", "weather_coverage_pct", "valid_sat_pct", *STATIC_COLUMNS}


def week_stage(week):
    w = int(week)
    for idx, (lo, hi) in enumerate(STAGES):
        if lo <= w <= hi:
            return idx
    return 0 if w < STAGES[0][0] else len(STAGES) - 1


def nass_available_at(load_time, first_seen):
    stamp = pd.to_datetime(load_time, errors="coerce")
    if pd.isna(stamp):
        return first_seen
    if stamp.tzinfo is None:
        # When Quick Stats omits the timezone, allow the full load day to pass, even in Hawaii.
        stamp = (stamp.normalize() + pd.Timedelta(days=1)).tz_localize("Pacific/Honolulu")
    return min(stamp.tz_convert("UTC"), first_seen)


def read_nass_yields(cache, counties, end_year, *, availability_mode="operational"):
    if availability_mode not in {"operational", "strict"}:
        raise ValueError("availability_mode must be 'operational' or 'strict'.")
    counties = {str(fips).zfill(5) for fips in counties}
    states = sorted({fips[:2] for fips in counties})
    batches = [cache / "nass" / state / f"{year}.json" for state in states
               for year in range(1981, end_year + 1)]
    if not any(path.is_file() for path in batches):
        supplied = cache / "yields.parquet"
        if not supplied.is_file():
            raise ValueError(f"No county yield records in {cache}. Run ingest.py.")
        result = pd.read_parquet(supplied)
        if "yield_available_at" not in result:
            raise ValueError("yields.parquet needs a yield_available_at column for the publication date.")
        county_match = result.county_fips.astype("string").str.zfill(5).isin(counties)
        return result.loc[county_match & pd.to_numeric(result.year).between(1981, end_year)]

    records = []
    for path in batches:
        if not path.is_file():
            raise ValueError(f"Missing NASS file {path}. Run ingest.py to download it.")
        seen = path.with_suffix(".seen")
        first_seen = (pd.to_datetime(seen.read_text(), utc=True) if seen.exists()
                      else pd.Timestamp.now(tz="UTC"))
        for row in json.loads(path.read_text())["data"]:
            fips = (row.get("state_ansi") or "") + (row.get("county_ansi") or "")
            if fips in counties:
                value = pd.to_numeric(str(row["Value"]).replace(",", ""), errors="coerce")
                if pd.notna(value):
                    yr = int(row["year"])
                    archive_loaded = nass_available_at(row.get("load_time"), first_seen)
                    # Operationally, NASS County Estimates publish by late February of year + 1.
                    # Preserving that prevents 5-year Census load_time overwrites from erasing history.
                    op_avail = min(archive_loaded, pd.Timestamp(year=yr + 1, month=3, day=15, tz="UTC"))
                    available = archive_loaded if availability_mode == "strict" else op_avail
                    records.append((fips, yr, float(value), available, archive_loaded))
    columns = [*KEY, "actual_yield_bpa", "yield_available_at", "archive_loaded_at"]
    result = pd.DataFrame(records, columns=columns).sort_values("yield_available_at")
    result = result.drop_duplicates(columns[:3], keep="first")
    if result.empty:
        raise ValueError("USDA returned no numeric corn grain yields for these counties and years.")
    if result.duplicated(KEY).any():
        raise ValueError("USDA returned two different yields for the same county and year.")
    return result


def known_before_season(frame, year):
    past = frame.loc[frame.year < year]
    if "yield_available_at" in past:
        first_monday = pd.Timestamp(date.fromisocalendar(int(year), 18, 1), tz="UTC")
        past = past.loc[past.yield_available_at.le(first_monday)]
    return past


def _huber_1d(xc, y, alpha=10.0, epsilon=1.35, non_negative=True, n_iter=20):
    """Penalized 1D Huber M-estimator via IRLS with MAD scale (warning-free and fast)."""
    xc = np.asarray(xc, dtype=float)
    y = np.asarray(y, dtype=float)
    sxx = float(np.dot(xc, xc))
    if len(xc) < 2 or sxx <= 0:
        return float(np.median(y)), 0.0
    b0 = float(np.median(y))
    b1 = float(np.dot(xc, y - b0) / (sxx + alpha))
    if non_negative:
        b1 = max(0.0, b1)
    w = np.ones_like(y)
    for _ in range(n_iter):
        resid = y - (b0 + b1 * xc)
        mad = float(np.median(np.abs(resid - np.median(resid)))) * 1.4826
        scale = max(mad, float(np.std(y)) * 1e-3, 1e-6)
        cutoff = epsilon * scale
        w = np.where(np.abs(resid) <= cutoff, 1.0, cutoff / (np.abs(resid) + 1e-12))
        w_sum = float(w.sum())
        xw = float(np.dot(w, xc) / w_sum)
        yw = float(np.dot(w, y) / w_sum)
        dx = xc - xw
        denom = float(np.dot(w, dx * dx)) + alpha
        b1_new = float(np.dot(w, dx * (y - yw)) / denom)
        if non_negative:
            b1_new = max(0.0, b1_new)
        b0_new = yw - b1_new * xw
        if abs(b1_new - b1) < 1e-8 and abs(b0_new - b0) < 1e-8:
            b0, b1 = b0_new, b1_new
            break
        b0, b1 = b0_new, b1_new
    return b0, b1


def fit_panel_trend(past):
    """Fit robust Huber linear trends with non-negative slope and regional slope pooling."""
    valid = past.dropna(subset=["actual_yield_bpa"])
    if valid.empty:
        return {}
    multi_county = valid["county_fips"].nunique() > 1
    reg_slope = 0.0
    if multi_county:
        centered = valid.copy()
        centered["xc"] = centered["year"] - centered.groupby("county_fips")["year"].transform("mean")
        centered["yc"] = (centered["actual_yield_bpa"]
                          - centered.groupby("county_fips")["actual_yield_bpa"].transform("mean"))
        if len(centered) >= 4 and np.ptp(centered["xc"]) > 0:
            _, reg_slope = _huber_1d(centered["xc"], centered["yc"], alpha=10.0)

    params = {}
    for fips, grp in valid.groupby("county_fips"):
        x = grp["year"].to_numpy(dtype=float)
        y = grp["actual_yield_bpa"].to_numpy(dtype=float)
        n = len(x)
        if n < 2:
            continue
        x_bar = float(x.mean())
        xc = x - x_bar
        huber_intercept, local_slope = _huber_1d(xc, y, alpha=10.0)
        if multi_county:
            weight = n / (n + TREND_SLOPE_PRIOR_YEARS)
            slope = weight * local_slope + (1.0 - weight) * reg_slope
            intercept = float(np.median(y - slope * xc)) if abs(slope - local_slope) > 1e-9 else huber_intercept
        else:
            slope = local_slope
            intercept = huber_intercept
        params[str(fips)] = (intercept, slope, x_bar)
    return params


def eval_trend_series(params, county_fips, years):
    out = np.full(len(years), np.nan, dtype=float)
    for idx, (fips, yr) in enumerate(zip(county_fips, years)):
        entry = params.get(str(fips))
        if entry is not None:
            intercept, slope, x_bar = entry
            val = intercept + slope * (float(yr) - x_bar)
            if val > 0:
                out[idx] = val
    return out


def detrend(yields):
    """Compute strictly out-of-sample robust yield trends for every county and year."""
    cols = KEY + ["actual_yield_bpa"]
    if "yield_available_at" in yields:
        cols.append("yield_available_at")
    history = yields[cols].copy().sort_values(KEY).reset_index(drop=True)
    history["county_fips"] = history.county_fips.astype("string").str.zfill(5)
    if "yield_available_at" in history:
        history["yield_available_at"] = pd.to_datetime(history.yield_available_at, utc=True, format="mixed")
    if history.duplicated(KEY).any():
        raise ValueError("Expected one annual yield per county and year.")
    history["trend_yield_bpa"] = np.nan
    known = history.dropna(subset=["actual_yield_bpa"])
    for year in sorted(history["year"].unique()):
        past = known_before_season(known, year)
        if past.empty:
            continue
        params = fit_panel_trend(past)
        mask = history["year"] == year
        history.loc[mask, "trend_yield_bpa"] = eval_trend_series(
            params, history.loc[mask, "county_fips"], history.loc[mask, "year"],
        )
    history["yield_pct_dev"] = 100.0 * (history.actual_yield_bpa / history.trend_yield_bpa - 1.0)
    return history


def fit_normalizer(past, dynamic_cols, static_cols):
    """Fit county-week anomaly moments strictly on past seasons."""
    cw_stats, w_stats, static_stats = {}, {}, {}
    for col in dynamic_cols:
        if col not in past.columns:
            continue
        valid = past[["county_fips", "week", col]].dropna()
        if valid.empty:
            continue
        w_grp = valid.groupby("week")[col].agg(["mean", "std", "count"])
        w_dict = {}
        for wk, row in w_grp.iterrows():
            std = float(row["std"]) if row["count"] >= 2 and np.isfinite(row["std"]) and row["std"] > 1e-6 else 1.0
            w_dict[int(wk)] = [float(row["mean"]), std]
        if w_dict:
            w_stats[col] = w_dict
        cw_grp = valid.groupby(["county_fips", "week"])[col].agg(["mean", "std", "count"])
        cw_dict = {}
        for (fips, wk), row in cw_grp.iterrows():
            if row["count"] >= 3 and np.isfinite(row["std"]) and row["std"] > 1e-6:
                cw_dict[f"{fips}|{int(wk)}"] = [float(row["mean"]), float(row["std"])]
        if cw_dict:
            cw_stats[col] = cw_dict

    for col in static_cols:
        if col not in past.columns:
            continue
        vals = past[col].dropna()
        if len(vals) >= 2 and float(vals.std()) > 1e-6:
            static_stats[col] = [float(vals.mean()), float(vals.std())]

    sq_cols = [c for c in dynamic_cols if "precip" in c and c in w_stats]
    return {
        "dynamic": [c for c in dynamic_cols if c in w_stats],
        "static": list(static_stats),
        "sq_cols": sq_cols,
        "cw_stats": cw_stats,
        "w_stats": w_stats,
        "static_stats": static_stats,
    }


def apply_normalizer(frame, normalizer):
    out = pd.DataFrame(index=frame.index)
    fips_vals = frame["county_fips"].astype("string").str.zfill(5).to_numpy()
    week_vals = pd.to_numeric(frame["week"], errors="coerce").fillna(0).astype(int).to_numpy()
    for col in normalizer["dynamic"]:
        raw = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float) if col in frame else np.full(len(frame), np.nan)
        cw_map = normalizer["cw_stats"].get(col, {})
        w_map = normalizer["w_stats"].get(col, {})
        # Nearest available week fallback keeps unseen boundary weeks stable.
        w_keys = np.array(sorted(w_map), dtype=int) if w_map else np.array([], dtype=int)
        means = np.full(len(frame), np.nan, dtype=float)
        stds = np.full(len(frame), np.nan, dtype=float)
        for i, (f, w) in enumerate(zip(fips_vals, week_vals)):
            pair = cw_map.get(f"{f}|{w}")
            if pair is None:
                pair = w_map.get(int(w))
                if pair is None and w_keys.size:
                    nearest = int(w_keys[np.argmin(np.abs(w_keys - w))])
                    pair = w_map[nearest]
            if pair is not None:
                means[i], stds[i] = pair[0], pair[1]
        z = np.where(np.isfinite(raw) & np.isfinite(means) & (stds > 1e-6), (raw - means) / stds, np.nan)
        out[f"{col}_z"] = np.clip(z, -4.0, 4.0)
    for col in normalizer["sq_cols"]:
        zcol = f"{col}_z"
        if zcol in out:
            # Quadratic moisture anomaly captures inverted-U response (floods and drought).
            out[f"{col}_z_sq"] = out[zcol] ** 2
    for col in normalizer["static"]:
        mean, std = normalizer["static_stats"][col]
        raw = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=float) if col in frame else np.full(len(frame), np.nan)
        out[f"{col}_z"] = np.clip(np.where(np.isfinite(raw), (raw - mean) / std, np.nan), -4.0, 4.0)
    return out


def conformal_quantile(scores, q_target, n_eff):
    """Finite-sample conformal quantile using independent-year degrees of freedom."""
    s = np.asarray(scores, dtype=float)
    s = s[np.isfinite(s)]
    n = len(s)
    if n == 0:
        return 12.0
    if n == 1:
        return float(max(s[0], 10.0))
    eff = max(2, int(n_eff))
    lvl = min(1.0, q_target * (eff + 1.0) / eff)
    emp = float(np.quantile(s, lvl, method="linear"))
    if eff >= 10:
        return emp
    sd = max(float(np.std(s, ddof=1)), 4.0)
    t_est = float(np.mean(s)) + float(student_t.ppf(q_target, df=eff - 1)) * sd * np.sqrt(1.0 + 1.0 / eff)
    blend = eff / 10.0
    return blend * emp + (1.0 - blend) * t_est


def _make_lgbm(alpha, n_rows, n_county_years):
    from lightgbm import LGBMRegressor

    # Scale tree capacity to independent county-years, not pseudoreplicated weekly rows.
    leaves = 4 if n_county_years < 30 else (7 if n_county_years < 120 else 12)
    depth = 3 if n_county_years < 30 else 4
    min_child = max(8, int(n_rows * (0.22 if n_county_years < 30 else 0.05)))
    n_est = 35 if n_county_years < 30 else 60
    reg_l2 = 15.0 if n_county_years < 30 else 5.0
    # Use smooth L2 objective for the center head on tiny samples; quantile L1 on larger panels.
    obj = "regression" if (alpha == 0.50 and n_county_years < 40) else "quantile"
    return LGBMRegressor(
        objective=obj, alpha=alpha, n_estimators=n_est, learning_rate=0.05,
        num_leaves=leaves, max_depth=depth, min_child_samples=min_child,
        reg_lambda=reg_l2, random_state=17, n_jobs=1,
        deterministic=True, force_col_wise=True, verbosity=-1,
    )


def _stage_weights(frame, w_mid):
    kw = np.exp(-0.5 * ((frame["week"].to_numpy(dtype=float) - w_mid) / HORIZON_BANDWIDTH) ** 2)
    cy_sum = pd.Series(kw, index=frame.index).groupby([frame["county_fips"], frame["year"]]).transform("sum")
    sw = np.where(cy_sum > 0, kw / cy_sum, 0.0)
    mean = sw.mean()
    return sw / mean if mean > 0 else np.ones(len(frame), dtype=float)


def _optimal_shrinkage(preds, target, n_years):
    if n_years < 5 or len(preds) < 5:
        return 0.0
    denom = float(np.dot(preds, preds)) + 1e-6
    return float(np.clip(np.dot(preds, target) / denom, 0.0, 1.0))


def fit_fold(past, past_yields, inputs):
    """Fit stage-localized anomaly models with year-blocked shrinkage and CQR calibration."""
    dynamic_cols = [c for c in inputs if c not in {"week", *STATIC_COLUMNS} and c in past.columns and past[c].notna().any()]
    static_cols = [c for c in STATIC_COLUMNS if c in inputs and c in past.columns and past[c].notna().any()]
    normalizer = fit_normalizer(past, dynamic_cols, static_cols)
    z_past = apply_normalizer(past, normalizer)

    past_years = sorted(int(y) for y in past["year"].unique())
    n_years = len(past_years)
    n_cv = min(5, n_years) if n_years >= 3 else 0
    year_to_fold = {yr: idx % n_cv for idx, yr in enumerate(past_years)} if n_cv else {}

    # Compute true out-of-fold detrended deviations so calibration includes trend extrapolation error.
    loyo_dev = {}
    if n_cv >= 2:
        for fid in range(n_cv):
            val_yrs = {yr for yr, f in year_to_fold.items() if f == fid}
            sub_tp = fit_panel_trend(past_yields.loc[~past_yields["year"].isin(val_yrs)])
            val_rows = past_yields.loc[past_yields["year"].isin(val_yrs)]
            tr = eval_trend_series(sub_tp, val_rows["county_fips"], val_rows["year"])
            for (_, r), tval in zip(val_rows.iterrows(), tr):
                if np.isfinite(tval) and tval > 0 and np.isfinite(r["actual_yield_bpa"]):
                    loyo_dev[(str(r["county_fips"]), int(r["year"]))] = 100.0 * (float(r["actual_yield_bpa"]) / tval - 1.0)
    if not loyo_dev:
        for _, r in past[KEY + ["yield_pct_dev"]].drop_duplicates(KEY).iterrows():
            loyo_dev[(str(r["county_fips"]), int(r["year"]))] = float(r["yield_pct_dev"])

    clim_vals = np.array(list(loyo_dev.values()), dtype=float)
    clim_years = len({yr for _, yr in loyo_dev})
    clim_bounds = (
        -conformal_quantile(-clim_vals, 0.90, clim_years),
        float(np.median(clim_vals)) if len(clim_vals) >= 5 else 0.0,
        conformal_quantile(clim_vals, 0.90, clim_years),
    )

    stages_bundle = {}
    ridge_bundle = {}
    for st_id, (w_lo, w_hi) in enumerate(STAGES):
        w_mid = 0.5 * (w_lo + w_hi)
        loc_mask = (past["week"] - w_mid).abs().le(HORIZON_RADIUS)
        sub_p = past.loc[loc_mask]
        if sub_p.empty:
            continue
        sub_z = z_past.loc[loc_mask]
        cols = [c for c in sub_z.columns if sub_z[c].notna().sum() >= 3 and float(sub_z[c].std()) > 1e-6]
        if not cols:
            cols = list(sub_z.columns[:1])
        if not cols:
            continue
        x_stage = sub_z[cols].fillna(0.0)
        y_stage = sub_p["yield_pct_dev"].to_numpy(dtype=float)
        sw = _stage_weights(sub_p, w_mid)
        in_stage = sub_p["week"].between(w_lo, w_hi).to_numpy()

        oof_r, oof_q10, oof_q50, oof_q90, oof_y, oof_yrs = [], [], [], [], [], set()
        if n_cv >= 2:
            for fid in range(n_cv):
                val_yrs = {yr for yr, f in year_to_fold.items() if f == fid}
                tr_m = ~sub_p["year"].isin(val_yrs).to_numpy()
                va_m = sub_p["year"].isin(val_yrs).to_numpy() & in_stage
                if not va_m.any() or tr_m.sum() < 6:
                    continue
                n_cy_tr = int(sub_p.iloc[tr_m][KEY].drop_duplicates().shape[0])
                ridge_cv = Ridge(alpha=25.0).fit(x_stage.iloc[tr_m], y_stage[tr_m], sample_weight=sw[tr_m])
                pr = ridge_cv.predict(x_stage.iloc[va_m])
                qs = []
                for alpha in QUANTILES:
                    mdl = _make_lgbm(alpha, int(tr_m.sum()), n_cy_tr)
                    mdl.fit(x_stage.iloc[tr_m], y_stage[tr_m], sample_weight=sw[tr_m])
                    qs.append(mdl.predict(x_stage.iloc[va_m]))
                va_df = sub_p.iloc[va_m][KEY].assign(r=pr, q10=qs[0], q50=qs[1], q90=qs[2])
                for _, agg in va_df.groupby(KEY, as_index=False).mean().iterrows():
                    key = (str(agg["county_fips"]), int(agg["year"]))
                    if key in loyo_dev:
                        oof_r.append(float(agg["r"]))
                        oof_q10.append(float(agg["q10"]))
                        oof_q50.append(float(agg["q50"]))
                        oof_q90.append(float(agg["q90"]))
                        oof_y.append(loyo_dev[key])
                        oof_yrs.add(int(agg["year"]))

        oof_r, oof_q10, oof_q50, oof_q90, oof_y = map(np.array, (oof_r, oof_q10, oof_q50, oof_q90, oof_y))
        n_cal_years = len(oof_yrs)
        lam_r = _optimal_shrinkage(oof_r, oof_y, n_cal_years)
        lam_l = _optimal_shrinkage(oof_q50, oof_y, n_cal_years)
        if len(oof_y) >= 3:
            adj_lo = conformal_quantile(lam_l * oof_q10 - oof_y, 0.90, n_cal_years)
            adj_hi = conformal_quantile(oof_y - lam_l * oof_q90, 0.90, n_cal_years)
            adj_med = 0.0
        else:
            adj_lo, adj_med, adj_hi = -clim_bounds[0], 0.0, clim_bounds[2]

        n_cy_full = int(sub_p[KEY].drop_duplicates().shape[0])
        models = [_make_lgbm(a, len(x_stage), n_cy_full).fit(x_stage, y_stage, sample_weight=sw)
                  for a in QUANTILES]
        ridge_full = Ridge(alpha=25.0).fit(x_stage, y_stage, sample_weight=sw)
        stages_bundle[st_id] = {
            "columns": cols, "quantiles": models, "shrink": lam_l,
            "adj": [float(adj_lo), float(adj_med), float(adj_hi)],
        }
        ridge_bundle[st_id] = {"columns": cols, "model": ridge_full, "shrink": lam_r}

    fold_bundle = {"normalizer": normalizer, "stages": stages_bundle, "clim_bounds": list(clim_bounds)}
    return fold_bundle, ridge_bundle


def _nearest_stage(stages, st_id):
    if st_id in stages:
        return stages[st_id]
    if str(st_id) in stages:
        return stages[str(st_id)]
    keys = sorted(int(k) for k in stages)
    nearest = keys[int(np.argmin(np.abs(np.array(keys) - st_id)))]
    return stages[nearest] if nearest in stages else stages[str(nearest)]


def predict_quantiles(bundle, year, feature_rows, trend_yield_bpa):
    """Return calibrated P10, median and P90 in bushels per acre for the selected year."""
    fold = bundle["folds"][int(year)]
    trend = np.broadcast_to(np.asarray(trend_yield_bpa, dtype=float), (len(feature_rows),))
    # Support legacy flat-fold format if encountered.
    if "stages" not in fold:
        x = feature_rows[fold["columns"]].replace([np.inf, -np.inf], np.nan)
        dev = np.column_stack([model.predict(x) for model in fold["quantiles"]])
        return np.sort(np.maximum(0.0, trend[:, None] * (1.0 + dev / 100.0)), axis=1)

    z_frame = apply_normalizer(feature_rows.replace([np.inf, -np.inf], np.nan), fold["normalizer"])
    weeks = pd.to_numeric(feature_rows["week"], errors="coerce").fillna(STAGES[0][0]).astype(int).to_numpy()
    stage_ids = np.array([week_stage(w) for w in weeks], dtype=int)
    devs = np.zeros((len(feature_rows), 3), dtype=float)
    for st_id in np.unique(stage_ids):
        mask = stage_ids == st_id
        stage = _nearest_stage(fold["stages"], int(st_id))
        x_st = z_frame.iloc[mask].reindex(columns=stage["columns"]).fillna(0.0)
        lam = float(stage["shrink"])
        adj_lo, adj_med, adj_hi = stage["adj"]
        raw = np.column_stack([lam * np.asarray(m.predict(x_st), dtype=float) for m in stage["quantiles"]])
        devs[mask, 0] = raw[:, 0] - adj_lo
        devs[mask, 1] = raw[:, 1] + adj_med
        devs[mask, 2] = raw[:, 2] + adj_hi
    return np.sort(np.maximum(0.0, trend[:, None] * (1.0 + devs / 100.0)), axis=1)


def _predict_ridge(fold, ridge_stages, feature_rows, trend_yield_bpa):
    z_frame = apply_normalizer(feature_rows.replace([np.inf, -np.inf], np.nan), fold["normalizer"])
    weeks = pd.to_numeric(feature_rows["week"], errors="coerce").fillna(STAGES[0][0]).astype(int).to_numpy()
    stage_ids = np.array([week_stage(w) for w in weeks], dtype=int)
    dev = np.zeros(len(feature_rows), dtype=float)
    for st_id in np.unique(stage_ids):
        mask = stage_ids == st_id
        stage = _nearest_stage(ridge_stages, int(st_id))
        x_st = z_frame.iloc[mask].reindex(columns=stage["columns"]).fillna(0.0)
        dev[mask] = float(stage["shrink"]) * stage["model"].predict(x_st)
    return np.maximum(0.0, np.asarray(trend_yield_bpa, dtype=float) * (1.0 + dev / 100.0))


def walk_forward(features, yields, *, inputs=INPUTS):
    features, yields = features.copy(), yields.copy()
    for frame in (features, yields):
        frame["county_fips"] = frame.county_fips.astype("string").str.zfill(5)
        frame["year"] = pd.to_numeric(frame.year, errors="raise").astype(int)
    if features.duplicated(KEY + ["week"]).any():
        raise ValueError("Duplicate county/year/week in the feature table.")
    if "yield_available_at" in yields:
        yields["yield_available_at"] = pd.to_datetime(yields.yield_available_at, utc=True, format="mixed")
    features["as_of_date"] = pd.to_datetime(features.as_of_date, utc=True)
    present_inputs = [c for c in inputs if c in features.columns]
    features[present_inputs] = features[present_inputs].replace([np.inf, -np.inf], np.nan)
    physical = [c for c in present_inputs if c not in NON_PHYSICAL]

    yield_cols = [*KEY, "actual_yield_bpa"]
    if "yield_available_at" in yields:
        yield_cols.append("yield_available_at")
    yields_clean = yields[yield_cols].drop_duplicates(KEY).sort_values(KEY).reset_index(drop=True)
    rows = features.merge(yields_clean, on=KEY, how="left", validate="many_to_one")
    rows = rows.sort_values(KEY + ["week"]).dropna(subset=physical, how="all")

    bundle = {"folds": {}}
    forecasts = []
    for year in sorted(rows.year.unique()):
        past_yields = known_before_season(yields_clean, year).dropna(subset=["actual_yield_bpa"]).copy()
        if past_yields.year.nunique() < 2:
            continue
        trend_params = fit_panel_trend(past_yields)
        if not trend_params:
            continue
        # In-fold detrending gives clean training residuals strictly from years < year.
        past_yields["trend_yield_bpa"] = eval_trend_series(trend_params, past_yields.county_fips, past_yields.year)
        past_yields["yield_pct_dev"] = 100.0 * (past_yields.actual_yield_bpa / past_yields.trend_yield_bpa - 1.0)
        past = known_before_season(rows, year).drop(columns=["trend_yield_bpa", "yield_pct_dev"], errors="ignore")
        past = past.merge(past_yields[[*KEY, "trend_yield_bpa", "yield_pct_dev"]], on=KEY, how="inner")
        past = past.dropna(subset=["yield_pct_dev"])
        if past.year.nunique() < 2:
            continue

        columns = [name for name in present_inputs if past[name].notna().any()]
        shared = [name for name in physical if name in columns]
        test = rows.loc[rows.year == year].dropna(subset=shared, how="all").copy()
        test["trend_yield_bpa"] = eval_trend_series(trend_params, test.county_fips, test.year)
        test = test.dropna(subset=["trend_yield_bpa"])
        if test.empty:
            continue

        fold, ridge_stages = fit_fold(past, past_yields, columns)
        if not fold["stages"]:
            continue
        bundle["folds"][int(year)] = fold
        test[FORECASTS] = predict_quantiles(bundle, year, test, test.trend_yield_bpa)
        test["ridge_bpa"] = _predict_ridge(fold, ridge_stages, test, test.trend_yield_bpa)
        clim_lo, _, clim_hi = fold["clim_bounds"]
        test["clim_p10_bpa"] = np.maximum(0.0, test.trend_yield_bpa * (1.0 + clim_lo / 100.0))
        test["clim_p90_bpa"] = np.maximum(0.0, test.trend_yield_bpa * (1.0 + clim_hi / 100.0))
        forecasts.append(test)

    if not forecasts:
        raise ValueError("No weeks could be forecast. Training needs two earlier years with weather "
                         "or satellite data, published yields, and a county trend estimate. "
                         "A forecast week must share at least one measured input with those years.")
    combined = pd.concat(forecasts, ignore_index=True).sort_values(KEY + ["week"])
    combined["pred_pct_dev"] = 100.0 * (combined.pred_p50_bpa / combined.trend_yield_bpa - 1.0)
    season = combined.groupby(KEY)
    consecutive = season["as_of_date"].diff().eq(pd.Timedelta(days=7))
    combined["delta_7d_bpa"] = season["pred_p50_bpa"].diff().where(consecutive)
    combined["is_oos"] = True
    scores = combined[["as_of_date", *KEY, "week", "actual_yield_bpa", *FORECASTS,
                       "ridge_bpa", "trend_yield_bpa", "clim_p10_bpa", "clim_p90_bpa"]].reset_index(drop=True)
    bundle["ridge_oos"] = scores[[*KEY, "week", "pred_p50_bpa", "trend_yield_bpa", "ridge_bpa"]].copy()
    bundle["clim_oos"] = scores[[*KEY, "week", "clim_p10_bpa", "trend_yield_bpa", "clim_p90_bpa"]].copy()
    return combined[OUTPUTS].reset_index(drop=True), bundle, scores


def _pinball(actual, pred, q):
    diff = actual - pred
    return float(np.maximum(q * diff, (q - 1.0) * diff).mean())


def year_clustered_skill_ci(observed, model_col, trend_col="trend_yield_bpa", n_boot=400):
    """Year-clustered bootstrap 90% CI for RMSE skill (%) accounting for spatial correlation."""
    by_year = []
    for _, grp in observed.groupby("year"):
        e_m = (grp[model_col] - grp["actual_yield_bpa"]).to_numpy(dtype=float) ** 2
        e_t = (grp[trend_col] - grp["actual_yield_bpa"]).to_numpy(dtype=float) ** 2
        by_year.append((e_m.sum(), e_t.sum(), len(grp)))
    if len(by_year) < 5:
        return np.nan, np.nan
    arr = np.array(by_year, dtype=float)
    rng = np.random.default_rng(17)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    m_sum = arr[idx, 0].sum(axis=1)
    t_sum = arr[idx, 1].sum(axis=1)
    valid = t_sum > 0
    if not valid.any():
        return np.nan, np.nan
    skills = 100.0 * (1.0 - np.sqrt(m_sum[valid] / t_sum[valid]))
    return float(np.percentile(skills, 5)), float(np.percentile(skills, 95))


def print_benchmarks(scores):
    def report(label, subset):
        observed = subset.dropna(subset=["actual_yield_bpa"])
        if observed.empty:
            print(f"{label:<25} no forecasts with a reported harvest")
            return
        columns = ["pred_p50_bpa", "ridge_bpa", "trend_yield_bpa"]
        errors = observed[columns].sub(observed.actual_yield_bpa, axis="index")
        lgbm, ridge, trend = np.sqrt(errors.pow(2).mean())
        skill = 100.0 * (1.0 - lgbm / trend) if trend > 0 else np.nan
        lo_ci, hi_ci = year_clustered_skill_ci(observed, "pred_p50_bpa")
        ci_txt = f"[{lo_ci:+.1f}%, {hi_ci:+.1f}%]" if np.isfinite(lo_ci) else "n<5 yrs"
        cov = 100.0 * observed.actual_yield_bpa.between(observed.pred_p10_bpa, observed.pred_p90_bpa).mean()
        pb_lgbm = np.mean([_pinball(observed.actual_yield_bpa, observed[c], q)
                           for q, c in zip(QUANTILES, FORECASTS)])
        pb_clim = np.mean([
            _pinball(observed.actual_yield_bpa, observed.clim_p10_bpa, 0.10),
            _pinball(observed.actual_yield_bpa, observed.trend_yield_bpa, 0.50),
            _pinball(observed.actual_yield_bpa, observed.clim_p90_bpa, 0.90),
        ])
        print(f"{label:<25} {len(observed):5d} {lgbm:8.2f} {ridge:8.2f} {trend:8.2f} "
              f"{skill:+6.1f}% {ci_txt:>16s} {cov:5.1f}% {pb_lgbm:5.2f}/{pb_clim:4.2f}")

    print("Forecast RMSE (bu/acre), 90% year-clustered skill CI, P10-P90 coverage, and mean pinball (LGBM/Clim)")
    print(f"{'Period':<25} {'Weeks':>5} {'LGBM':>8} {'Ridge':>8} {'Trend':>8} "
          f"{'Skill':>7} {'90% CI':>16} {'Cov':>6} {'Pinball':>10}")
    for week in (22, 28, 34, 40):
        report(f"Week {week}", scores.loc[scores.week == week])
    report("July–August", scores.loc[scores.as_of_date.dt.month.isin([7, 8])])
    for year, label in [(2012, "2012 drought"), (2019, "2019 wet/late planting")]:
        report(label, scores.loc[scores.year == year])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--availability-mode", choices=("operational", "strict"), default="operational")
    args = parser.parse_args()
    data = args.data_dir
    if not (data / "features.parquet").is_file():
        parser.exit(1, f"Missing features.parquet in {data}. Run ingest.py then features.py.\n")
    features = pd.read_parquet(data / "features.parquet")
    if features.empty:
        parser.exit(1, "features.parquet has no county-weeks. Run ingest.py, then features.py.\n")
    try:
        yields = read_nass_yields(data / "cache", features.county_fips.unique(), int(features.year.max()),
                                  availability_mode=args.availability_mode)
        predictions, bundle, scores = walk_forward(features, yields)
    except ValueError as exc:
        parser.exit(1, f"Training stopped: {exc}\n")
    with TemporaryDirectory(dir=data) as temporary:
        staging = Path(temporary)
        predictions.to_parquet(staging / "predictions.parquet", index=False)
        with (staging / "model1_lgbm.pkl").open("wb") as handle:
            pickle.dump(bundle, handle, protocol=pickle.HIGHEST_PROTOCOL)
        for name in ("model1_lgbm.pkl", "predictions.parquet"):
            (staging / name).replace(data / name)
    print(f"Saved forecasts for {len(predictions)} of {len(features)} county-weeks "
          f"across {len(bundle['folds'])} held-out years.")
    print_benchmarks(scores)


if __name__ == "__main__":
    main()
