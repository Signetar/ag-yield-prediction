"""Download USDA corn yields, crop progress, PRISM weather and satellite imagery."""

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import time
import warnings
import zipfile

from dotenv import load_dotenv
import numpy as np
import pandas as pd
import requests

from features import (
    atomic_path, cdl_cropland_mask, county_grid, modis_indices, prism_county_mean, sentinel_patch,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = DATA / "cache"
DEFAULT_COUNTY = "19169"
COUNTIES = {
    "19169": "Story County, Iowa",
    "19109": "Kossuth County, Iowa",
    "19187": "Webster County, Iowa",
    "19149": "Plymouth County, Iowa",
    "17113": "McLean County, Illinois",
    "17075": "Iroquois County, Illinois",
    "17019": "Champaign County, Illinois",
    "31041": "Custer County, Nebraska",
    "31079": "Hall County, Nebraska",
    "31141": "Platte County, Nebraska",
    "27091": "Martin County, Minnesota",
    "27129": "Renville County, Minnesota",
    "27127": "Redwood County, Minnesota",
    "18181": "White County, Indiana",
    "18007": "Benton County, Indiana",
}
VARIABLES = ("ppt", "tmin", "tmax", "vpdmax")
PRISM = "https://services.nacse.org/prism/data/get"
NASS = "https://quickstats.nass.usda.gov/api/api_GET/"
COUNTY_SERVICE = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/"
    "Generalized_ACS2024/State_County/MapServer/11/query"
)
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
MODIS = "modis-13Q1-061"
CDL = "usda-cdl"
SENTINEL = "sentinel-2-l2a"
MODIS_BANDS = (
    "250m_16_days_NDVI",
    "250m_16_days_EVI",
    "250m_16_days_NIR_reflectance",
    "250m_16_days_MIR_reflectance",
    "250m_16_days_pixel_reliability",
)
GRANULE_ID = re.compile(r"M[OY]D13Q1\.A\d{7}\.h\d{2}v\d{2}\.061\.\d{13}")
SAT_COLUMNS = [
    "date", "available_at", "operational_available_at",
    "ndvi_mean", "ndvi_p10", "ndvi_p90", "evi_mean", "nirv_mean", "lswi_mean", "valid_sat_pct",
]
# Operational publication latencies for retrospective backtesting on overwritten archives:
# PRISM provisional daily grids publish the next afternoon in Oregon (42h -> Sat ready by Mon 00Z).
PRISM_LATENCY = pd.Timedelta(hours=42)
# MODIS 16-day composites publish within ~3 days of composite end date.
MODIS_LATENCY = pd.Timedelta(days=3)


def county_geometry(fips, cache=CACHE):
    if not re.fullmatch(r"[0-9]{5}", fips):
        raise ValueError(f"Expected a five-digit county FIPS code, got {fips!r}.")
    path = cache / "counties" / f"{fips}.geojson"
    if not path.exists():
        response = requests.get(COUNTY_SERVICE, params={
            "where": f"GEOID='{fips}'", "outFields": "GEOID", "outSR": 4326,
            "returnGeometry": "true", "f": "geojson",
        }, timeout=45)
        response.raise_for_status()
        features = response.json().get("features", [])
        if len(features) != 1 or features[0]["geometry"]["type"] not in {"Polygon", "MultiPolygon"}:
            raise ValueError(f"Expected one county boundary from the Census service for FIPS {fips}.")
        with atomic_path(path) as temp:
            temp.write_text(json.dumps(features[0]["geometry"]))
    return json.loads(path.read_text())


def cache_nass(counties, end_year, cache=CACHE):
    key = os.getenv("NASS_API_KEY", "").strip()
    requests_needed = [(state, year, cache / "nass" / state / f"{year}.json")
                       for state in sorted({f[:2] for f in counties})
                       for year in range(1981, end_year + 1)]
    if not key and any(not path.exists() for _, _, path in requests_needed):
        raise ValueError("Set NASS_API_KEY in .env to download the missing USDA yield records.")
    for state, year, path in requests_needed:
        path.parent.mkdir(parents=True, exist_ok=True)
        seen = path.with_suffix(".seen")
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                seen.unlink(missing_ok=True)
                fetch_nass_batch(state, year, path, key)
            if not seen.exists():
                with atomic_path(seen) as temp:
                    temp.write_text(pd.Timestamp.now(tz="UTC").isoformat())


def fetch_nass_batch(state, year, path, key):
    params = {
        "key": key, "state_fips_code": state, "year": year, "source_desc": "SURVEY",
        "agg_level_desc": "COUNTY", "freq_desc": "ANNUAL", "reference_period_desc": "YEAR",
        "short_desc": "CORN, GRAIN - YIELD, MEASURED IN BU / ACRE", "domain_desc": "TOTAL",
        "format": "JSON",
    }
    try:
        response = requests.get(NASS, params=params, timeout=60)
        response.raise_for_status()
    except requests.RequestException:
        raise RuntimeError(f"Quick Stats request failed for state {state} in {year}. Check NASS_API_KEY and the connection.") from None
    payload = response.json()
    if not isinstance(payload.get("data"), list):
        raise ValueError(f"Quick Stats returned no data list for state {state} in {year}.")
    with atomic_path(path) as temp:
        temp.write_bytes(response.content)


def cache_nass_progress(counties, start_year, end_year, cache=CACHE):
    """Download weekly state-level USDA Corn Progress and Condition reports."""
    key = os.getenv("NASS_API_KEY", "").strip()
    requests_needed = [(state, year, cache / "nass_progress" / state / f"{year}.json")
                       for state in sorted({f[:2] for f in counties})
                       for year in range(start_year, end_year + 1)]
    if not key and any(not path.exists() for _, _, path in requests_needed):
        return
    for state, year, path in requests_needed:
        path.parent.mkdir(parents=True, exist_ok=True)
        seen = path.with_suffix(".seen")
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.exists():
                seen.unlink(missing_ok=True)
                rows = []
                for stat in ("PROGRESS", "CONDITION"):
                    params = {
                        "key": key, "state_fips_code": state, "year": year, "source_desc": "SURVEY",
                        "agg_level_desc": "STATE", "freq_desc": "WEEKLY", "commodity_desc": "CORN",
                        "statisticcat_desc": stat, "domain_desc": "TOTAL", "format": "JSON",
                    }
                    try:
                        resp = requests.get(NASS, params=params, timeout=60)
                        if resp.status_code == 400:
                            continue
                        resp.raise_for_status()
                        rows.extend(resp.json().get("data", []))
                    except (requests.RequestException, ValueError):
                        warnings.warn(f"Could not fetch NASS {stat} for state {state} in {year}.")
                with atomic_path(path) as temp:
                    temp.write_text(json.dumps({"data": rows}))
            if not seen.exists():
                with atomic_path(seen) as temp:
                    temp.write_text(pd.Timestamp.now(tz="UTC").isoformat())


def download_prism(variable, day, cache=CACHE):
    """Each PRISM grid covers the country, so all counties share its 24-hour download limit."""
    if variable not in VARIABLES:
        raise ValueError(f"Unknown PRISM variable {variable!r}")
    stamp = pd.Timestamp(day).strftime("%Y%m%d")
    path = cache / "prism" / variable / f"{stamp}.zip"
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".attempt").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return path
        attempt = os.fstat(lock.fileno())
        if attempt.st_size and time.time() - attempt.st_mtime < 86400:
            raise RuntimeError(f"A request for PRISM {variable}/{stamp} was made within the past 24 hours. Retry after that period.")
        lock.write(b"1")
        lock.flush()
        os.fsync(lock.fileno())
        response = requests.get(f"{PRISM}/us/4km/{variable}/{stamp}", timeout=90)
        response.raise_for_status()
        with atomic_path(path) as temp:
            temp.write_bytes(response.content)
            with zipfile.ZipFile(temp) as archive:
                if not any(n.endswith(".tif") for n in archive.namelist()) or archive.testzip():
                    raise ValueError(f"Invalid PRISM grid for {variable}/{stamp}")
            with atomic_path(path.with_suffix(".seen")) as seen:
                seen.write_text(pd.Timestamp.now(tz="UTC").isoformat())
    return path


def release_dates(variable, year, newest_grid, cache):
    if year < 2014:
        return {}
    path = cache / "prism" / variable / f"{year}-releases.tsv"
    if not path.exists() or path.stat().st_mtime < newest_grid:
        url = f"{PRISM}/releaseDate/us/4km/{variable}/{year}0401/{year}1031"
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        with atomic_path(path) as temp:
            temp.write_bytes(response.content)
    releases = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) > 1 and all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", f) for f in fields[:2]):
            end_of_day = pd.Timestamp(fields[1]) + pd.Timedelta(days=1)
            releases[fields[0]] = end_of_day.tz_localize("America/Los_Angeles").tz_convert("UTC")
    return releases


def weather_season(year, geometry, cache, crop_grid=None):
    records = []
    days = pd.date_range(f"{year}-04-01", f"{year}-10-31")
    for variable in VARIABLES:
        grids = [download_prism(variable, day, cache) for day in days]
        releases = release_dates(variable, year, max(p.stat().st_mtime for p in grids), cache)
        for day, grid in zip(days, grids):
            seen = grid.with_suffix(".seen")
            first_seen = pd.Timestamp(seen.read_text()) if seen.exists() else pd.Timestamp.now(tz="UTC")
            published = releases.get(day.date().isoformat(), first_seen)
            day_utc = day.tz_localize("UTC")
            available = min(published, first_seen) if published >= day_utc else first_seen
            op_available = day_utc + PRISM_LATENCY
            val = prism_county_mean(grid, geometry, crop_grid=crop_grid)
            records.append((day, available, op_available, variable, val))
    return pd.DataFrame(records, columns=["date", "available_at", "operational_available_at", "variable", "value"])


def _utc(value):
    return pd.to_datetime(value, utc=True)


def _scenes(collection, geometry, start, end):
    import pystac_client
    from rasterio.features import bounds

    search = pystac_client.Client.open(STAC).search(
        collections=[collection], bbox=bounds(geometry),
        datetime=f"{start.isoformat()}/{end.isoformat()}", max_items=None,
    )
    groups = defaultdict(list)
    for item in search.items():
        meta = item.properties
        first = _utc(meta.get("start_datetime") or meta["datetime"])
        last = _utc(meta.get("end_datetime") or first)
        if collection == MODIS and not meta.get("end_datetime"):
            day = re.search(r"\.A(\d{7})\.", item.id)
            if day:
                first = pd.to_datetime(day[1], format="%Y%j", utc=True)
            last = first.normalize() + pd.Timedelta(days=16) - pd.Timedelta(seconds=1)
        if start <= last <= end:
            groups[last.normalize()].append((last, item))
    return groups


def _archive_dates(geometry, start, end):
    from rasterio.features import bounds

    try:
        response = requests.get("https://cmr.earthdata.nasa.gov/search/granules.umm_json", params={
            "short_name[]": ["MOD13Q1", "MYD13Q1"], "version": "061", "page_size": 2000,
            "bounding_box": ",".join(map(str, bounds(geometry))),
            "temporal": f"{start:%Y-%m-%dT%H:%M:%SZ},{end:%Y-%m-%dT%H:%M:%SZ}",
        }, timeout=60)
        response.raise_for_status()
        entries = response.json()["items"]
    except (requests.RequestException, ValueError, KeyError) as exc:
        warnings.warn(f"Could not read MODIS release dates ({exc}). Using image publication dates or the first download.")
        return {}
    releases = {}
    for entry in entries:
        granule = entry["umm"]
        dates = [p["Date"] for p in granule.get("ProviderDates", []) if p["Type"] == "Insert"]
        if dates:
            dates.extend(p["Date"] for p in granule["ProviderDates"] if p["Type"] == "Update")
            if entry["meta"].get("revision-date"):
                dates.append(entry["meta"]["revision-date"])
            releases[granule["GranuleUR"].removesuffix(".hdf")] = max(map(_utc, dates))
    return releases


def _released(item, archive, seen):
    candidates = []
    for key in MODIS_BANDS:
        if key not in item.assets:
            continue
        asset = item.assets[key]
        fields = asset.extra_fields
        identities = [asset.href, item.id]
        if "hdf" in item.assets:
            identities.append(item.assets["hdf"].href)
        granule = GRANULE_ID.search(" ".join(identities))
        dates = [archive[granule[0]]] if granule and granule[0] in archive else []
        if fields.get("published"):
            dates.append(_utc(fields["published"]))
        if dates and fields.get("updated"):
            dates.append(_utc(fields["updated"]))
        candidates.append(max(dates, default=seen))
    return max(candidates, default=seen)


def _save_chip(path, **arrays):
    with atomic_path(path) as temp, temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


def cropland_mask(fips, year, geometry, cache):
    """Build or load a strictly lagged (< year) row-crop mask on the 250 m county grid."""
    grid = county_grid(geometry, 250)
    transform, inside = grid
    path = Path(cache) / "cdl" / str(fips) / f"{year}.npz"
    if path.exists():
        with np.load(path) as cached:
            mask = cached["mask"].astype(bool)
            if mask.shape == inside.shape and mask.any():
                return transform, mask
    # Use up to 3 prior CDL seasons (< year) to prevent in-season crop-map leakage.
    prior_years = [y for y in range(max(2008, year - 3), year)]
    if not prior_years:
        return grid
    try:
        import pystac_client
        from rasterio.features import bounds

        search = pystac_client.Client.open(STAC).search(
            collections=[CDL], bbox=bounds(geometry),
            datetime=f"{prior_years[0]}-01-01T00:00:00Z/{prior_years[-1]}-12-31T23:59:59Z",
            max_items=20,
        )
        items = [it for it in search.items()
                 if "data" in it.assets and any(str(y) in it.id for y in prior_years)]
        if not items:
            return grid
        mask = cdl_cropland_mask(items, grid)
        cropland_pct = 100.0 * float(mask.sum()) / float(inside.sum())
        _save_chip(path, mask=mask, cropland_pct=cropland_pct)
        return transform, mask
    except Exception as exc:
        warnings.warn(f"CDL cropland mask unavailable for {fips}/{year} ({exc}); using full county polygon.")
        return grid


def satellite_season(fips, year, geometry, cache, crop_grid=None):
    folder = Path(cache) / "modis" / str(fips) / str(year)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = Path(cache) / "observations" / str(fips) / str(year) / "satellite.parquet"
    if manifest.exists():
        return pd.read_parquet(manifest)
    start, end = _utc(f"{year}-03-01"), _utc(f"{year}-11-01")
    groups = _scenes(MODIS, geometry, start, end)
    archive = _archive_dates(geometry, start, end) if groups else {}
    grid = county_grid(geometry, 250)
    crop_mask = crop_grid[1] if crop_grid is not None else grid[1]
    denom = float(crop_mask.sum())
    rows = []
    for day, items in sorted(groups.items()):
        path = folder / f"{day:%Y-%m-%d}.npz"
        if not path.exists():
            bands = modis_indices(items, grid, MODIS_BANDS, crop_mask=crop_mask)
            seen = pd.Timestamp.now(tz="UTC")
            releases = [max(last, _released(item, archive, seen)) for last, item in items]
            obs_end = max(last for last, _ in items)
            _save_chip(
                path, ndvi=bands["ndvi"], evi=bands["evi"], nirv=bands["nirv"], lswi=bands["lswi"],
                available_at=max(releases).isoformat(),
                operational_available_at=(obs_end + MODIS_LATENCY).isoformat(),
                date=obs_end.isoformat(),
            )
        with np.load(path) as chip:
            valid = chip["ndvi"][np.isfinite(chip["ndvi"])]
            mean, p10, p90 = (float(valid.mean()), *map(float, np.percentile(valid, [10, 90]))) if valid.size else (np.nan,) * 3
            evi = float(np.nanmean(chip["evi"])) if "evi" in chip and np.isfinite(chip["evi"]).any() else np.nan
            nirv = float(np.nanmean(chip["nirv"])) if "nirv" in chip and np.isfinite(chip["nirv"]).any() else np.nan
            lswi = float(np.nanmean(chip["lswi"])) if "lswi" in chip and np.isfinite(chip["lswi"]).any() else np.nan
            obs_dt = _utc(str(chip["date"]))
            op_dt = (_utc(str(chip["operational_available_at"]))
                     if "operational_available_at" in chip else obs_dt + MODIS_LATENCY)
            rows.append([obs_dt, _utc(str(chip["available_at"])), op_dt,
                         mean, p10, p90, evi, nirv, lswi, 100.0 * valid.size / denom])
    result = pd.DataFrame(rows, columns=SAT_COLUMNS)
    with atomic_path(manifest) as temp:
        result.to_parquet(temp, index=False)
    return result


def inspection_chip(fips, monday, geometry, cache):
    end = _utc(monday)
    folder = Path(cache) / "inspection" / str(fips)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{end:%Y-%m-%d}.npz"
    if not path.exists():
        best, rgb, ndvi, caption = 0, np.empty(0), None, ""
        if end.year >= 2015:
            from pystac_client.exceptions import APIError

            try:
                groups = _scenes(SENTINEL, geometry, end - pd.Timedelta(days=7), end)
            except (APIError, requests.RequestException) as exc:
                warnings.warn(f"Could not reach the Sentinel-2 catalog ({exc}). Looking for a MODIS image.")
                groups = {}
            grid = county_grid(geometry, 120) if groups else None
            for day, items in sorted(groups.items(), reverse=True):
                color, ix = sentinel_patch(items, grid)
                count = np.isfinite(ix).sum()
                if count > best:
                    best, rgb, ndvi = count, color, ix
                    caption = f"Sentinel-2, {day:%Y-%m-%d}, {100 * count / grid[1].sum():.0f}% of county pixels clear"
        if not best:
            scenes = satellite_season(fips, end.year, geometry, cache)
            for date in sorted(scenes.loc[scenes.date <= end, "date"], reverse=True):
                source = Path(cache) / "modis" / str(fips) / str(end.year) / f"{date:%Y-%m-%d}.npz"
                with np.load(source) as chip:
                    ndvi = chip["ndvi"]
                if np.isfinite(ndvi).any():
                    caption = f"MODIS composite ending {date:%Y-%m-%d}"
                    break
            if not caption:
                raise LookupError(f"No clear image covers this county by {end:%Y-%m-%d}.")
        _save_chip(path, rgb=rgb, ndvi=ndvi, caption=f"{caption} (historical image, possibly reprocessed later)")
    with np.load(path) as chip:
        rgb = chip["rgb"]
        return (rgb if rgb.size else None), chip["ndvi"], str(chip["caption"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counties", nargs="+", default=[DEFAULT_COUNTY], metavar="FIPS")
    parser.add_argument("--corn-belt", action="store_true",
                        help="Ingest the 15-county Corn Belt panel across IA, IL, NE, MN and IN.")
    parser.add_argument("--start-year", type=int, default=2005)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    counties = list(COUNTIES) if args.corn_belt else args.counties
    if not 2000 <= args.start_year <= args.end_year <= datetime.now(timezone.utc).year:
        parser.error("select years from 2000 through the current year, with the start year first")
    if any(not re.fullmatch(r"[0-9]{5}", fips) for fips in counties):
        parser.error("--counties expects five-digit FIPS codes")
    cache = args.data_dir / "cache"
    load_dotenv(ROOT / ".env")
    try:
        cache_nass(counties, args.end_year, cache)
        cache_nass_progress(counties, args.start_year, args.end_year, cache)
    except ValueError as error:
        parser.exit(1, f"{error}\n")
    for fips in dict.fromkeys(counties):
        geometry = county_geometry(fips, cache)
        for year in range(args.start_year, args.end_year + 1):
            folder = cache / "observations" / fips / str(year)
            weather, satellite = folder / "weather.parquet", folder / "satellite.parquet"
            print(f"{fips} {year}", flush=True)
            crop_grid = None
            if not weather.exists() or not satellite.exists():
                crop_grid = cropland_mask(fips, year, geometry, cache)
            if not weather.exists():
                with atomic_path(weather) as temp:
                    weather_season(year, geometry, cache, crop_grid=crop_grid).to_parquet(temp, index=False)
            if not satellite.exists():
                satellite_season(fips, year, geometry, cache, crop_grid=crop_grid)


if __name__ == "__main__":
    main()
