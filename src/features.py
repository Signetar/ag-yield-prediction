"""Build weekly county features from observations available by Monday at 00:00 UTC."""

import argparse
from contextlib import contextmanager
from datetime import date
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
WEATHER_VARS = ["ppt", "tmin", "tmax", "vpdmax"]
SAT_CORE_COLUMNS = ["ndvi_mean", "ndvi_p10", "ndvi_p90", "valid_sat_pct"]
SAT_EXTRA_COLUMNS = ["evi_mean", "nirv_mean", "lswi_mean"]
SAT_COLUMNS = [*SAT_CORE_COLUMNS, *SAT_EXTRA_COLUMNS]
PROGRESS_COLUMNS = ["pct_planted", "pct_silking", "pct_good_excellent"]
STATIC_COLUMNS = ["county_lat", "cropland_pct"]
FEATURE_COLUMNS = [
    *SAT_COLUMNS, "ndvi_change_14d",
    "precip_cum_mm", "precip_spring_mm", "precip_repro_mm", "precip_14d_mm",
    "gdd_cum", "heat_days", "edd_30c", "edd_repro_30c", "tmin_warm_nights",
    "vpd_mean_kpa", "vpd_max_kpa", "vpd_14d_kpa", "dry_spell_days", "vpd_dry_spell",
    "weather_coverage_pct", *PROGRESS_COLUMNS, *STATIC_COLUMNS,
]
AUDIT_COLUMNS = [
    "weather_date_max", "weather_available_at_max",
    "satellite_date_max", "satellite_available_at_max",
]
OPTIONAL_AUDIT_COLUMNS = ["progress_available_at_max"]
# USDA Cropland Data Layer classes representing active corn/soybean row crops.
CDL_ROW_CROP_CLASSES = (1, 5, 12, 13, 225, 226, 228, 237, 241)
MIN_WINDOW_COVERAGE = 0.90
PROGRESS_LATENCY = pd.Timedelta(hours=45)  # Sunday week_ending -> Monday 21:00 UTC report


@contextmanager
def atomic_path(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def county_grid(geometry, meters):
    from rasterio.features import bounds, geometry_mask
    from rasterio.transform import from_origin
    from rasterio.warp import transform_geom

    # Equal-area projection keeps pixel weights uniform across latitudes and tiles.
    polygon = transform_geom("EPSG:4326", "EPSG:5070", geometry)
    left, bottom, right, top = bounds(polygon)
    shape = (int(np.ceil((top - bottom) / meters)), int(np.ceil((right - left) / meters)))
    transform = from_origin(left, top, meters, meters)
    inside = geometry_mask([polygon], shape, transform, invert=True)
    if not inside.any():
        raise ValueError("No pixel center falls inside the county at this resolution.")
    return transform, inside


def county_latitude(geometry):
    from rasterio.features import bounds

    _, south, _, north = bounds(geometry)
    return 0.5 * (south + north)


def prism_county_mean(grid, geometry, crop_grid=None):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.mask import mask
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_geom
    from rasterio.windows import Window

    with ZipFile(grid) as archive:
        tif = next(n for n in archive.namelist() if n.endswith(".tif"))
    with rasterio.open(f"zip://{grid.resolve()}!{tif}") as src:
        if crop_grid is not None:
            transform, crop_mask = crop_grid
            if crop_mask.any():
                height, width = crop_mask.shape
                with WarpedVRT(src, crs="EPSG:5070", transform=transform, width=width,
                               height=height, resampling=Resampling.nearest,
                               dtype="float32", nodata=np.nan) as vrt:
                    values = vrt.read(1, window=Window(0, 0, width, height))
                valid = values[crop_mask]
                valid = valid[np.isfinite(valid)]
                return float(valid.mean()) if valid.size else np.nan
        shape = transform_geom("EPSG:4326", src.crs, geometry)
        values, _ = mask(src, [shape], crop=True, filled=False, indexes=1)
        return float(values.mean()) if values.count() else np.nan


def read_bands(item, keys, grid, resamplings=None):
    import planetary_computer
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window

    transform, mask = grid
    height, width = mask.shape
    result = []
    for idx, key in enumerate(keys):
        asset = item.assets[key]
        if "cloud-optimized" not in (asset.media_type or ""):
            raise ValueError(f"{item.id}/{key} has no cloud-optimized GeoTIFF media type.")
        href = planetary_computer.sign(asset.href)
        resamp = resamplings[idx] if resamplings is not None else Resampling.nearest
        # GDAL streams only the blocks intersecting the county bounding box.
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(href) as src:
            with WarpedVRT(src, crs="EPSG:5070", transform=transform, width=width,
                           height=height, resampling=resamp, dtype="float32", nodata=np.nan) as vrt:
                band = vrt.read(1, window=Window(0, 0, width, height))
        band[~mask] = np.nan
        result.append(band)
    return result


def cdl_cropland_mask(items, grid):
    """Build a county row-crop mask from strictly prior-year USDA CDL items."""
    from rasterio.enums import Resampling

    _, inside = grid
    cropland = np.zeros(inside.shape, dtype=bool)
    for item in items:
        key = "data" if "data" in item.assets else next(iter(item.assets))
        # Mode resampling at 250 m preserves dominant 30 m land-cover class.
        (classes,) = read_bands(item, (key,), grid, resamplings=(Resampling.mode,))
        valid = np.isfinite(classes)
        cropland |= valid & np.isin(np.rint(classes).astype(int), CDL_ROW_CROP_CLASSES)
    cropland &= inside
    return cropland if cropland.any() else inside.copy()


def modis_indices(items, grid, keys, crop_mask=None):
    """Extract cloud-masked MODIS NDVI, EVI, NIRv and LSWI on the county grid."""
    shape = grid[1].shape
    target_mask = grid[1] if crop_mask is None else (grid[1] & crop_mask)
    out = {name: np.full(shape, np.nan, dtype="float32") for name in ("ndvi", "evi", "nirv", "lswi")}
    for _, item in sorted(items, key=lambda pair: pair[1].id):
        if len(keys) == 2:
            raw_ndvi, qa = read_bands(item, keys, grid)
            good = target_mask & (qa == 0) & (raw_ndvi >= -2000) & (raw_ndvi <= 10000) & np.isnan(out["ndvi"])
            out["ndvi"][good] = raw_ndvi[good] * 0.0001
        else:
            raw_ndvi, raw_evi, raw_nir, raw_mir, qa = read_bands(item, keys, grid)
            clear = target_mask & (qa == 0)
            good_ndvi = clear & (raw_ndvi >= -2000) & (raw_ndvi <= 10000) & np.isnan(out["ndvi"])
            out["ndvi"][good_ndvi] = raw_ndvi[good_ndvi] * 0.0001
            good_evi = clear & (raw_evi >= -2000) & (raw_evi <= 10000) & np.isnan(out["evi"])
            out["evi"][good_evi] = raw_evi[good_evi] * 0.0001
            nir = np.where((raw_nir >= 0) & (raw_nir <= 10000), raw_nir * 0.0001, np.nan)
            mir = np.where((raw_mir >= 0) & (raw_mir <= 10000), raw_mir * 0.0001, np.nan)
            good_nirv = good_ndvi & np.isfinite(nir)
            out["nirv"][good_nirv] = out["ndvi"][good_nirv] * nir[good_nirv]
            denom = nir + mir
            good_lswi = clear & np.isfinite(nir) & np.isfinite(mir) & (denom > 0) & np.isnan(out["lswi"])
            out["lswi"][good_lswi] = np.clip((nir[good_lswi] - mir[good_lswi]) / denom[good_lswi], -1, 1)
    return out


def modis_ndvi(items, grid, keys):
    return modis_indices(items, grid, keys[:2])["ndvi"]


def sentinel_patch(items, grid):
    from rasterio.enums import Resampling

    ndvi = np.full(grid[1].shape, np.nan, dtype="float32")
    rgb = np.full((*ndvi.shape, 3), np.nan, dtype="float32")
    resamplings = (Resampling.average, Resampling.average, Resampling.average,
                   Resampling.average, Resampling.nearest)
    for _, item in sorted(items, key=lambda pair: pair[1].id):
        red, green, blue, nir, scl = read_bands(item, ("B04", "B03", "B02", "B08", "SCL"), grid, resamplings)
        # ESA added a 1000-DN reflectance offset in processing baseline 04.00.
        measured = (red > 0) & (green > 0) & (blue > 0) & (nir > 0)
        offset = 1000 if float(item.properties["s2:processing_baseline"]) >= 4 else 0
        red, green, blue, nir = [b - offset for b in (red, green, blue, nir)]
        good = measured & np.isin(scl, [4, 5, 6]) & (red + nir > 0) & np.isnan(ndvi)
        ndvi[good] = np.clip((nir[good] - red[good]) / (nir[good] + red[good]), -1, 1)
        rgb[good] = np.clip(np.stack((red[good], green[good], blue[good]), axis=-1) / 3000, 0, 1)
    return rgb, ndvi


def prepare_vintages(frame, values, keys):
    present = [c for c in values if c in frame.columns]
    cols = ["date", "available_at", *present]
    frame = frame.loc[:, cols].copy()
    for col in ("date", "available_at"):
        frame[col] = pd.to_datetime(frame[col], utc=True, format="mixed")
    frame = frame.dropna(subset=["date", "available_at"]).drop_duplicates()
    if frame.duplicated([*keys, "available_at"]).any():
        raise ValueError(f"Observations disagree for the same {keys} and publication time.")
    return frame.sort_values(["date", "available_at"])


def observed_window(series, min_coverage=MIN_WINDOW_COVERAGE):
    """Return valid observations and coverage ratio when a window meets minimum completeness."""
    if series.empty:
        return series.iloc[:0], 0.0
    valid = series.dropna()
    coverage = len(valid) / len(series)
    if coverage < min_coverage:
        return series.iloc[:0], 0.0
    return valid, coverage


def scaled_sum(series, min_coverage=MIN_WINDOW_COVERAGE):
    valid, cov = observed_window(series, min_coverage)
    return float(valid.sum() / cov) if len(valid) else np.nan


def window_slice(series, win_start, win_end):
    if win_end <= win_start:
        return series.iloc[:0]
    return series.loc[(series.index >= win_start) & (series.index < win_end)]


def weather_features(weather, start, cutoff):
    # At midnight on Monday, Sunday is the last complete weather day.
    eligible = weather.loc[
        weather["date"].between(start, cutoff, inclusive="left")
        & (weather["available_at"] <= cutoff)
    ].drop_duplicates(["date", "variable"], keep="last")
    eligible = eligible.dropna(subset=["value"])
    days = pd.date_range(start, cutoff, inclusive="left", freq="D")
    daily = eligible.pivot(index="date", columns="variable", values="value")
    daily = daily.reindex(index=days, columns=WEATHER_VARS).astype(float)

    year = start.year
    spring_end = min(cutoff, pd.Timestamp(year=year, month=6, day=1, tz="UTC"))
    repro_start = pd.Timestamp(year=year, month=6, day=15, tz="UTC")
    repro_end = min(cutoff, pd.Timestamp(year=year, month=8, day=16, tz="UTC"))
    edd_repro_start = pd.Timestamp(year=year, month=7, day=1, tz="UTC")
    warm_night_start = pd.Timestamp(year=year, month=6, day=1, tz="UTC")
    recent_start = max(start, cutoff - pd.Timedelta(days=14))

    rain_valid, rain_cov = observed_window(daily["ppt"])
    tmax_valid, tmax_cov = observed_window(daily["tmax"])
    temps = daily[["tmin", "tmax"]].clip(10, 30)
    gdd_series = (temps["tmin"] + temps["tmax"]) / 2 - 10
    edd_series = (daily["tmax"] - 30.0).clip(lower=0.0)
    vpd_series = daily["vpdmax"] / 10.0  # PRISM hPa to kPa
    vpd_valid, _ = observed_window(vpd_series)
    vpd_recent, _ = observed_window(window_slice(vpd_series, recent_start, cutoff))

    # Active dry spell counts consecutive days since >= 1 mm rain when recent records exist.
    dry_days = np.nan
    vpd_dry_spell = np.nan
    if len(rain_valid):
        recent_rain = window_slice(daily["ppt"], recent_start, cutoff)
        if not recent_rain.empty and recent_rain.notna().mean() >= MIN_WINDOW_COVERAGE:
            filled = daily["ppt"].dropna()
            wet_positions = np.flatnonzero(filled.to_numpy() >= 1.0)
            dry_days = float(len(filled) - wet_positions[-1] - 1 if wet_positions.size else len(filled))
            # Multiply dry spell by atmospheric demand DURING the dry spell (not April mean).
            if dry_days == 0:
                vpd_dry_spell = 0.0 if len(vpd_valid) else np.nan
            else:
                spell_len = int(dry_days)
                spell_vpd = vpd_series.iloc[-spell_len:].dropna()
                if len(spell_vpd):
                    vpd_dry_spell = float(spell_vpd.mean()) * dry_days

    warm_nights = window_slice(daily["tmin"], warm_night_start, cutoff)
    warm_valid, warm_cov = observed_window(warm_nights)

    return {
        "precip_cum_mm": float(rain_valid.sum() / rain_cov) if len(rain_valid) else np.nan,
        "precip_spring_mm": scaled_sum(window_slice(daily["ppt"], start, spring_end)),
        "precip_repro_mm": scaled_sum(window_slice(daily["ppt"], repro_start, repro_end)),
        "precip_14d_mm": scaled_sum(window_slice(daily["ppt"], recent_start, cutoff)),
        "gdd_cum": scaled_sum(gdd_series),
        "heat_days": float((tmax_valid > 30.0).sum() / tmax_cov) if len(tmax_valid) else np.nan,
        "edd_30c": scaled_sum(edd_series),
        "edd_repro_30c": scaled_sum(window_slice(edd_series, edd_repro_start, repro_end)),
        "tmin_warm_nights": float((warm_valid > 20.0).sum() / warm_cov) if len(warm_valid) else np.nan,
        "vpd_mean_kpa": float(vpd_valid.mean()) if len(vpd_valid) else np.nan,
        "vpd_max_kpa": float(vpd_valid.max()) if len(vpd_valid) else np.nan,
        "vpd_14d_kpa": float(vpd_recent.mean()) if len(vpd_recent) else np.nan,
        "dry_spell_days": dry_days,
        "vpd_dry_spell": vpd_dry_spell,
        "weather_coverage_pct": 100.0 * float(daily.notna().to_numpy().mean()),
        "weather_date_max": eligible["date"].max(),
        "weather_available_at_max": eligible["available_at"].max(),
    }


def latest_satellite(satellite, cutoff):
    eligible = satellite.loc[
        (satellite["date"] <= cutoff) & (satellite["available_at"] <= cutoff)
    ]
    if eligible.empty:
        return None
    return eligible.iloc[-1]


def read_nass_progress(cache, state_fips, year, availability_mode="operational"):
    """Load weekly state-level USDA Corn Progress and Condition reports if cached."""
    path = Path(cache) / "nass_progress" / str(state_fips).zfill(2) / f"{year}.json"
    if not path.is_file():
        return pd.DataFrame(columns=["date", "available_at", *PROGRESS_COLUMNS])
    seen_path = path.with_suffix(".seen")
    first_seen = (pd.to_datetime(seen_path.read_text(), utc=True) if seen_path.exists()
                  else pd.Timestamp.now(tz="UTC"))
    rows = []
    for rec in json.loads(path.read_text()).get("data", []):
        week_end = pd.to_datetime(rec.get("week_ending"), utc=True, errors="coerce")
        val = pd.to_numeric(str(rec.get("Value", "")).replace(",", ""), errors="coerce")
        if pd.isna(week_end) or pd.isna(val):
            continue
        unit = str(rec.get("unit_desc", "")).upper()
        stat = str(rec.get("statisticcat_desc", "")).upper()
        if stat == "PROGRESS" and "PLANTED" in unit:
            metric = "pct_planted"
        elif stat == "PROGRESS" and "SILKING" in unit:
            metric = "pct_silking"
        elif stat == "CONDITION" and unit in {"PCT GOOD", "PCT EXCELLENT"}:
            metric = unit
        else:
            continue
        op_avail = week_end + PROGRESS_LATENCY
        if availability_mode == "strict":
            load = pd.to_datetime(rec.get("load_time"), errors="coerce")
            if pd.notna(load):
                load = (load.normalize() + pd.Timedelta(days=1)).tz_localize("Pacific/Honolulu").tz_convert("UTC") if load.tzinfo is None else load.tz_convert("UTC")
                avail = min(load, first_seen)
            else:
                avail = first_seen
        else:
            avail = op_avail
        rows.append((week_end, avail, metric, float(val)))
    if not rows:
        return pd.DataFrame(columns=["date", "available_at", *PROGRESS_COLUMNS])
    raw = pd.DataFrame(rows, columns=["date", "available_at", "metric", "value"])
    raw = raw.sort_values("available_at").drop_duplicates(["date", "metric"], keep="last")
    piv = raw.pivot(index="date", columns="metric", values="value")
    avail_by_date = raw.groupby("date")["available_at"].max()
    out = pd.DataFrame(index=piv.index)
    out["date"] = piv.index
    out["available_at"] = avail_by_date
    out["pct_planted"] = piv["pct_planted"] if "pct_planted" in piv else np.nan
    out["pct_silking"] = piv["pct_silking"] if "pct_silking" in piv else np.nan
    if "PCT GOOD" in piv and "PCT EXCELLENT" in piv:
        out["pct_good_excellent"] = piv["PCT GOOD"] + piv["PCT EXCELLENT"]
    else:
        out["pct_good_excellent"] = np.nan
    return out.reset_index(drop=True).sort_values(["date", "available_at"])


def latest_progress(progress, cutoff):
    if progress is None or progress.empty:
        return None
    eligible = progress.loc[(progress["date"] < cutoff) & (progress["available_at"] <= cutoff)]
    if eligible.empty:
        return None
    return eligible.iloc[-1]


def season_features(fips, year, weather, satellite, *, progress=None, static=None):
    """Keep all 25 Mondays, including weeks with no published observations."""
    start = pd.Timestamp(year=year, month=4, day=1, tz="UTC")
    weather = prepare_vintages(weather, ["variable", "value"], ["date", "variable"])
    if not weather["variable"].isin(WEATHER_VARS).all():
        raise ValueError("Expected one of the PRISM variables ppt, tmin, tmax or vpdmax.")
    if not (weather["date"] == weather["date"].dt.normalize()).all():
        raise ValueError("PRISM dates must use midnight UTC for the day of observation.")
    satellite = prepare_vintages(satellite, SAT_COLUMNS, ["date"])
    satellite = satellite.loc[satellite["date"] >= start]
    for col in SAT_COLUMNS:
        if col not in satellite.columns:
            satellite[col] = np.nan

    static = static or {}
    rows = []
    for week in range(18, 43):
        monday = pd.Timestamp(date.fromisocalendar(year, week, 1), tz="UTC")
        current = latest_satellite(satellite, monday)
        earlier = latest_satellite(satellite, monday - pd.Timedelta(days=14))
        used = [s for s in (current, earlier) if s is not None]
        prog = latest_progress(progress, monday)

        # Normalize NDVI velocity by actual elapsed composite days; stale composites are NaN.
        ndvi_change = np.nan
        if earlier is not None and current is not None:
            dt_days = (current["date"] - earlier["date"]).total_seconds() / 86400.0
            if dt_days > 0 and pd.notna(current["ndvi_mean"]) and pd.notna(earlier["ndvi_mean"]):
                ndvi_change = float(current["ndvi_mean"] - earlier["ndvi_mean"]) * (14.0 / dt_days)

        row = {
            "county_fips": str(fips).zfill(5), "year": year, "week": week,
            "as_of_date": monday, **weather_features(weather, start, monday),
            **{col: current[col] if current is not None else np.nan for col in SAT_COLUMNS},
            "ndvi_change_14d": ndvi_change,
            **{col: prog[col] if prog is not None else np.nan for col in PROGRESS_COLUMNS},
            "county_lat": float(static["county_lat"]) if "county_lat" in static else np.nan,
            "cropland_pct": float(static["cropland_pct"]) if "cropland_pct" in static else np.nan,
            "satellite_date_max": max((s["date"] for s in used), default=pd.NaT),
            "satellite_available_at_max": max((s["available_at"] for s in used), default=pd.NaT),
            "progress_available_at_max": prog["available_at"] if prog is not None else pd.NaT,
        }
        rows.append(row)
    result = pd.DataFrame(rows)
    for col in (*AUDIT_COLUMNS, *OPTIONAL_AUDIT_COLUMNS):
        result[col] = pd.to_datetime(result[col], utc=True)
    return result


def read_vintages(folder, name, availability_mode="operational"):
    """Load archive observations and any explicit real-time vintage snapshots."""
    if availability_mode not in {"operational", "strict"}:
        raise ValueError("availability_mode must be 'operational' or 'strict'.")
    archive_file = folder / f"{name}.parquet"
    vintage_file = folder / f"{name}_vintages.parquet"
    snapshots = []
    if archive_file.is_file():
        frame = pd.read_parquet(archive_file)
        if availability_mode == "operational" and "operational_available_at" in frame.columns:
            # Avoid wiping historical seasons when public archives overwrite provisional files.
            frame = frame.copy()
            frame["available_at"] = frame["operational_available_at"]
        snapshots.append(frame)
    if vintage_file.is_file():
        # Explicit user-archived vintages always honor their true recorded available_at.
        snapshots.append(pd.read_parquet(vintage_file))
    if not snapshots:
        raise FileNotFoundError(f"No {name} observations in {folder}. Run ingest.py first.")
    return pd.concat(snapshots, ignore_index=True)


def _county_static_context(cache, fips, year):
    static = {}
    geom_path = Path(cache) / "counties" / f"{fips}.geojson"
    if geom_path.is_file():
        static["county_lat"] = county_latitude(json.loads(geom_path.read_text()))
    cdl_path = Path(cache) / "cdl" / fips / f"{year}.npz"
    if cdl_path.is_file():
        with np.load(cdl_path) as data:
            if "cropland_pct" in data:
                static["cropland_pct"] = float(data["cropland_pct"])
    return static


def build_features(data, counties, start_year, end_year, *, availability_mode="operational"):
    data = Path(data)
    cache = data / "cache"
    rows = []
    for fips in dict.fromkeys(str(c).zfill(5) for c in counties):
        for year in range(start_year, end_year + 1):
            folder = cache / "observations" / fips / str(year)
            progress = read_nass_progress(cache, fips[:2], year, availability_mode=availability_mode)
            static = _county_static_context(cache, fips, year)
            rows.append(season_features(
                fips, year,
                read_vintages(folder, "weather", availability_mode=availability_mode),
                read_vintages(folder, "satellite", availability_mode=availability_mode),
                progress=progress, static=static,
            ))
    if not rows:
        raise ValueError("Select at least one county and a start year no later than the end year.")
    result = pd.concat(rows, ignore_index=True)
    with atomic_path(data / "features.parquet") as temp:
        result.to_parquet(temp, index=False)
    return result


if __name__ == "__main__":
    from ingest import COUNTIES, DEFAULT_COUNTY

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--counties", nargs="+", default=[DEFAULT_COUNTY])
    parser.add_argument("--corn-belt", action="store_true",
                        help="Build features for the 15-county Corn Belt panel.")
    parser.add_argument("--start-year", type=int, default=2005)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--availability-mode", choices=("operational", "strict"), default="operational")
    args = parser.parse_args()
    counties = list(COUNTIES) if args.corn_belt else args.counties
    table = build_features(args.data_dir, counties, args.start_year, args.end_year,
                           availability_mode=args.availability_mode)
    print(f"Wrote {len(table)} county-weeks to {args.data_dir / 'features.parquet'} ({args.availability_mode} mode)")
    print(table[["ndvi_mean", "evi_mean", "precip_cum_mm", "edd_30c", "vpd_14d_kpa"]].count().to_string())
