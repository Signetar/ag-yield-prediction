from datetime import date
from io import BytesIO
import pickle
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
import pandas as pd

import features
import train


def test_prism_cache_hit_skips_http(tmp_path, monkeypatch):
    import ingest
    from matplotlib.image import imsave

    tif, archive = BytesIO(), BytesIO()
    imsave(tif, np.array([[1.0]]), format="tiff", cmap="gray")
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("prism_ppt_us_4km_20120513.tif", tif.getvalue())
    get = Mock(return_value=Mock(content=archive.getvalue(), headers={}))
    monkeypatch.setattr("requests.get", get)
    arguments = ("ppt", date(2012, 5, 13), tmp_path)
    path = ingest.download_prism(*arguments)
    get.assert_called_once()
    assert path.read_bytes() == archive.getvalue()
    get.reset_mock()
    assert ingest.download_prism(*arguments) == path
    get.assert_not_called()


def test_next_year_yield_cannot_change_historical_forecasts():
    years = np.arange(1981, 2013)
    yields = pd.DataFrame({
        "county_fips": "19169", "year": years,
        "actual_yield_bpa": 115 + 1.6 * (years - 1981) + 12 * np.sin(years),
        "yield_available_at": pd.to_datetime([f"{year + 1}-03-01" for year in years], utc=True),
    })
    # The revised 2010 harvest figure first appeared in March 2012.
    yields.loc[yields.year == 2010, "yield_available_at"] = pd.Timestamp("2012-03-01", tz="UTC")
    rows = []
    for year in range(2005, 2013):
        for week in range(18, 43):
            monday = pd.Timestamp(date.fromisocalendar(year, week, 1), tz="UTC")
            row = dict.fromkeys(features.FEATURE_COLUMNS, np.nan)
            row.update(county_fips="19169", year=year, week=week, as_of_date=monday,
                       ndvi_mean=0.55 + 0.11 * np.sin(year) + 0.002 * week,
                       valid_sat_pct=90.0, precip_cum_mm=3.1 * week,
                       weather_coverage_pct=100.0)
            rows.append(row)
    weekly = pd.DataFrame(rows)
    changed = yields.copy()
    changed.loc[changed.year.isin([2010, 2012]), "actual_yield_bpa"] += 100
    targets = train.detrend(yields).query("year == 2011")
    changed_targets = train.detrend(changed).query("year == 2011")
    assert targets["yield_pct_dev"].notna().all()
    pd.testing.assert_frame_equal(targets, changed_targets, check_exact=True)

    original, bundle, scores = train.walk_forward(weekly, yields)
    rerun, revised_bundle, _ = train.walk_forward(weekly, changed)
    assert list(original.columns) == [
        "as_of_date", "year", "week", "county_fips", "trend_yield_bpa", "pred_p10_bpa",
        "pred_p50_bpa", "pred_p90_bpa", "pred_pct_dev", "delta_7d_bpa", "actual_yield_bpa",
        "valid_sat_pct", "is_oos",
    ]
    held_out = original.query("year == 2011").sort_values("week")
    assert held_out.week.tolist() == list(range(18, 43))
    assert held_out.is_oos.all()
    pd.testing.assert_frame_equal(held_out, rerun.query("year == 2011"), check_exact=True)
    saved = pickle.loads(pickle.dumps(bundle))
    ridge = saved["ridge_oos"]
    assert list(ridge) == ["county_fips", "year", "week", "pred_p50_bpa", "trend_yield_bpa", "ridge_bpa"]
    pd.testing.assert_frame_equal(ridge, scores[ridge.columns], check_exact=True)
    pd.testing.assert_frame_equal(ridge.query("year == 2011"),
                                  revised_bundle["ridge_oos"].query("year == 2011"), check_exact=True)
    sandbox = train.predict_quantiles(
        saved, 2011, weekly.query("year == 2011"),
        held_out.trend_yield_bpa,
    )
    np.testing.assert_array_equal(sandbox, held_out[train.FORECASTS].to_numpy())
    assert (np.diff(sandbox, axis=1) >= 0).all()


def test_feature_parquet_respects_monday_cutoff(tmp_path):
    cutoff = pd.Timestamp("2012-05-14", tz="UTC")
    revision_day = cutoff - pd.Timedelta(days=2)
    midday = cutoff + pd.Timedelta(hours=12)
    dates = pd.date_range("2012-04-01", "2012-10-21", tz="UTC")
    weather = pd.DataFrame([
        (day, day + pd.Timedelta(days=1), variable, value)
        for day in dates
        for variable, value in {"ppt": 1., "tmin": 15., "tmax": 31., "vpdmax": 12.}.items()
    ] + [(revision_day, cutoff, "ppt", 4.), (revision_day, midday, "ppt", 40.),
         (cutoff + pd.Timedelta(days=2), cutoff, "ppt", 9999.)],
        columns=["date", "available_at", "variable", "value"])
    satellite = pd.DataFrame([
        (cutoff - pd.Timedelta(days=16), cutoff - pd.Timedelta(days=14), .40),
        (revision_day, cutoff, .60),
        (revision_day, midday, .90),
        (pd.Timestamp("2012-10-31", tz="UTC"), cutoff, .99),
    ], columns=["date", "available_at", "ndvi_mean"])
    satellite = satellite.assign(ndvi_p10=satellite.ndvi_mean - .02,
                                 ndvi_p90=satellite.ndvi_mean + .02, valid_sat_pct=90.)

    observations = tmp_path / "cache/observations/19169/2012"
    observations.mkdir(parents=True)
    weather.to_parquet(observations / "weather.parquet", index=False)
    satellite.to_parquet(observations / "satellite.parquet", index=False)
    features.build_features(tmp_path, ["19169"], 2012, 2012)
    weekly = pd.read_parquet(tmp_path / "features.parquet").set_index("week")
    assert weekly.index.tolist() == list(range(18, 43))
    assert (weekly.as_of_date.dt.weekday == 0).all()
    assert (weekly.as_of_date == weekly.as_of_date.dt.normalize()).all()
    for column in features.AUDIT_COLUMNS:
        used = weekly[column].dropna()
        assert not used.empty and (used <= weekly.as_of_date.loc[used.index]).all()
    monday, following = weekly.loc[20], weekly.loc[21]
    assert monday.weather_available_at_max == monday.satellite_available_at_max == cutoff
    assert monday.precip_cum_mm == 46.0  # 43 complete days plus the midnight correction.
    assert following.precip_cum_mm == 89.0  # 50 days of rain, including the correction released last Monday at noon.
    assert monday.weather_date_max == cutoff - pd.Timedelta(days=1)
    assert monday.satellite_date_max == revision_day
    np.testing.assert_allclose([monday.gdd_cum, monday.heat_days, monday.vpd_mean_kpa],
                               [43 * 12.5, 43, 1.2])
    np.testing.assert_allclose([monday.ndvi_mean, following.ndvi_mean], [.60, .90])
    np.testing.assert_allclose(monday.ndvi_change_14d, .20)
    assert following.satellite_available_at_max == midday


def test_notebook_renders_without_local_forecasts(tmp_path, monkeypatch):
    import json
    from pathlib import Path

    import ingest
    import matplotlib
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(root)
    monkeypatch.setattr(ingest, "DATA", tmp_path / "data")
    monkeypatch.setattr(ingest, "CACHE", tmp_path / "data/cache")
    matplotlib.use("Agg", force=True)
    monkeypatch.setenv("IPYTHONDIR", str(tmp_path / "ipython"))
    notebook = json.loads((root / "notebooks/explore_model1.ipynb").read_text())
    shell = InteractiveShell.instance()
    formats = {}
    try:
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code" or cell["id"] == "install-packages":
                continue
            with capture_output() as captured:
                result = shell.run_cell("".join(cell["source"]), store_history=False)
            result.raise_error()
            # A widget reference alone leaves a static notebook viewer blank.
            visible = {mime for output in captured.outputs
                       if "application/vnd.jupyter.widget-view+json" not in output.data
                       for mime in output.data}
            assert captured.stdout.strip() or visible, cell["id"]
            formats[cell["id"]] = visible
        assert shell.user_ns["example_mode"]
        for cell_id in ("eval-point", "eval-intervals", "eval-harvests", "inspector", "trajectory"):
            assert "image/png" in formats[cell_id], cell_id
        assert "text/html" in formats["sandbox"]
    finally:
        InteractiveShell.clear_instance()


def test_operational_vs_strict_availability_modes(tmp_path):
    dates = pd.date_range("2012-04-01", "2012-10-21", tz="UTC")
    reprocessed = pd.Timestamp("2025-06-01", tz="UTC")
    weather = pd.DataFrame([
        (day, reprocessed, day + pd.Timedelta(hours=42), var, val)
        for day in dates
        for var, val in {"ppt": 2.0, "tmin": 14.0, "tmax": 28.0, "vpdmax": 15.0}.items()
    ], columns=["date", "available_at", "operational_available_at", "variable", "value"])
    satellite = pd.DataFrame([
        (pd.Timestamp("2012-05-01", tz="UTC"), reprocessed, pd.Timestamp("2012-05-04", tz="UTC"),
         0.45, 0.40, 0.50, 0.35, 0.18, 0.12, 92.0),
        (pd.Timestamp("2012-05-15", tz="UTC"), reprocessed, pd.Timestamp("2012-05-18", tz="UTC"),
         0.59, 0.52, 0.65, 0.46, 0.25, 0.18, 95.0),
    ], columns=["date", "available_at", "operational_available_at",
                "ndvi_mean", "ndvi_p10", "ndvi_p90", "evi_mean", "nirv_mean", "lswi_mean", "valid_sat_pct"])

    obs = tmp_path / "cache/observations/19169/2012"
    obs.mkdir(parents=True)
    weather.to_parquet(obs / "weather.parquet", index=False)
    satellite.to_parquet(obs / "satellite.parquet", index=False)

    # Strict mode filters out reprocessed 2025 archive timestamps.
    strict_df = features.build_features(tmp_path, ["19169"], 2012, 2012, availability_mode="strict")
    assert strict_df["precip_cum_mm"].isna().all()
    assert strict_df["ndvi_mean"].isna().all()

    # Operational mode preserves 2012 while still respecting physical Monday cutoffs and latencies.
    op_df = features.build_features(tmp_path, ["19169"], 2012, 2012, availability_mode="operational").set_index("week")
    assert op_df["precip_cum_mm"].notna().all()
    assert op_df.loc[20, "ndvi_mean"] == 0.45  # May 15 composite operationally ready May 18 (> May 14 Monday).
    assert op_df.loc[21, "ndvi_mean"] == 0.59  # Ready by May 21 Monday.
    for col in features.AUDIT_COLUMNS:
        used = op_df[col].dropna()
        assert not used.empty and (used <= op_df.as_of_date.loc[used.index]).all()


def test_gap_resilience_agronomic_features_and_ndvi_velocity():
    cutoff = pd.Timestamp("2012-07-16", tz="UTC")  # ISO week 29 Monday
    dates = pd.date_range("2012-04-01", "2012-07-15", tz="UTC")
    rows = []
    for day in dates:
        # Leave out a single day in April to verify it does not wipe out July features.
        if day == pd.Timestamp("2012-04-05", tz="UTC"):
            continue
        # Dry spell over the last 10 days (July 6–15) with extreme heat & high VPD.
        is_spell = day >= pd.Timestamp("2012-07-06", tz="UTC")
        rows.extend([
            (day, day + pd.Timedelta(days=1), "ppt", 0.0 if is_spell else 3.0),
            (day, day + pd.Timedelta(days=1), "tmin", 22.0 if is_spell else 14.0),
            (day, day + pd.Timedelta(days=1), "tmax", 35.0 if is_spell else 25.0),
            (day, day + pd.Timedelta(days=1), "vpdmax", 30.0 if is_spell else 10.0),
        ])
    weather = pd.DataFrame(rows, columns=["date", "available_at", "variable", "value"])
    # Stale satellite composite (same scene covers week 29 & 14d prior) vs 7-day cadence at week 27.
    sat = pd.DataFrame([
        (pd.Timestamp("2012-06-15", tz="UTC"), pd.Timestamp("2012-06-17", tz="UTC"), 0.70, 0.65, 0.75, 90.0),
        (pd.Timestamp("2012-06-22", tz="UTC"), pd.Timestamp("2012-06-24", tz="UTC"), 0.77, 0.72, 0.82, 92.0),
    ], columns=["date", "available_at", "ndvi_mean", "ndvi_p10", "ndvi_p90", "valid_sat_pct"])

    weekly = features.season_features("19169", 2012, weather, sat).set_index("week")
    w29 = weekly.loc[29]
    assert np.isfinite(w29["precip_cum_mm"])
    assert w29["dry_spell_days"] == 10.0
    # VPD during the active 10-day dry spell is 3.0 kPa (not diluted by April's 1.0 kPa).
    np.testing.assert_allclose(w29["vpd_dry_spell"], 30.0, rtol=1e-6)
    np.testing.assert_allclose(w29["edd_repro_30c"], 50.0, rtol=1e-6)  # 10 days * (35 - 30) °C
    np.testing.assert_allclose(w29["tmin_warm_nights"], 10.0, rtol=1e-6)
    # 7-day jump of +0.07 normalizes to +0.14 per 14 days at week 27 (July 2 Monday; 14d prior is June 18).
    np.testing.assert_allclose(weekly.loc[27, "ndvi_change_14d"], 0.14, rtol=1e-6)
    # By week 29 (July 16), no new scene arrived since June 22 -> stale composite gives NaN, not 0.0.
    assert pd.isna(w29["ndvi_change_14d"])
    # A genuine >10% weather outage (after July 15 through Oct) yields NaN cumulative rain by week 40.
    assert pd.isna(weekly.loc[40, "precip_cum_mm"])


def test_robust_detrending_resists_endpoint_drought_and_multi_county_cqr():
    rng = np.random.default_rng(7)
    counties = [f"19{i:03d}" for i in range(1, 9)]
    years = list(range(2005, 2021))
    # Verify Huber trend does not regress backward after a severe endpoint drought.
    shock_years = np.arange(2000, 2015)
    shock_yields = 155.0 + 2.0 * (shock_years - 2000)
    shock_yields[-2:] = [130.0, 120.0]
    shock_df = pd.DataFrame({"county_fips": "19169", "year": shock_years, "actual_yield_bpa": shock_yields})
    det = train.detrend(shock_df)
    assert det.loc[det.year == 2014, "trend_yield_bpa"].iloc[0] > 165.0

    # Synthetic multi-county panel with rainfed/irrigated heterogeneity and July silking stress.
    y_rows, f_rows = [], []
    base = {c: rng.uniform(140, 195) for c in counties}
    rain_n = {c: rng.uniform(360, 560) for c in counties}
    lat_c = {c: rng.uniform(40.0, 44.0) for c in counties}
    for y in years:
        syn_r, syn_h = rng.normal(0, 0.8), rng.normal(0, 0.8)
        if y == 2012:
            syn_r, syn_h = -2.3, 2.5
        for c in counties:
            rs = syn_r + rng.normal(0, 0.45)
            hs = syn_h + rng.normal(0, 0.45)
            dev = -7.5 * max(0.0, -rs) ** 1.2 - 5.5 * max(0.0, hs) ** 1.2 + rng.normal(0, 3.5)
            act = max(50.0, (base[c] + 1.8 * (y - 2005)) * (1.0 + dev / 100.0))
            y_rows.append((c, y, act, pd.Timestamp(f"{y + 1}-03-01", tz="UTC")))
            for w in range(18, 43):
                frac = (w - 17) / 25.0
                row = dict.fromkeys(features.FEATURE_COLUMNS, np.nan)
                row.update(
                    county_fips=c, year=y, week=w,
                    as_of_date=pd.Timestamp(date.fromisocalendar(y, w, 1), tz="UTC"),
                    precip_cum_mm=rain_n[c] * frac * (1.0 + 0.25 * rs),
                    precip_repro_mm=rain_n[c] * 0.4 * (1.0 + 0.3 * rs) if w >= 25 else np.nan,
                    edd_repro_30c=max(0.0, (20.0 + 25.0 * hs) * max(0.0, (w - 26) / 8.0)) if w >= 27 else 0.0,
                    vpd_14d_kpa=1.3 + 0.4 * (hs if w >= 26 else 0.0),
                    evi_mean=0.25 + 0.45 * np.sin(np.pi * frac) * (1.0 + 0.008 * dev * (1.0 if w >= 26 else 0.1)),
                    ndvi_mean=0.30 + 0.50 * np.sin(np.pi * frac) * (1.0 + 0.006 * dev * (1.0 if w >= 26 else 0.1)),
                    valid_sat_pct=90.0, weather_coverage_pct=100.0, county_lat=lat_c[c], cropland_pct=85.0,
                )
                f_rows.append(row)
    ydf = pd.DataFrame(y_rows, columns=["county_fips", "year", "actual_yield_bpa", "yield_available_at"])
    fdf = pd.DataFrame(f_rows)
    preds, bundle, scores = train.walk_forward(fdf, ydf)
    summer = scores.loc[scores.as_of_date.dt.month.isin([7, 8]) & (scores.year >= 2010)]
    lgbm_rmse = float(np.sqrt(((summer.pred_p50_bpa - summer.actual_yield_bpa) ** 2).mean()))
    trend_rmse = float(np.sqrt(((summer.trend_yield_bpa - summer.actual_yield_bpa) ** 2).mean()))
    cov = float(summer.actual_yield_bpa.between(summer.pred_p10_bpa, summer.pred_p90_bpa).mean())
    assert lgbm_rmse < trend_rmse
    assert 0.65 <= cov <= 0.95
    assert (preds.pred_p10_bpa <= preds.pred_p50_bpa).all()
    assert (preds.pred_p50_bpa <= preds.pred_p90_bpa).all()

