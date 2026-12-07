"""Load the Story County weather-only backtest or rebuild it from its two source CSVs.

The weather station is AMES-8-WSW (IA0200). Only months that ended before the
Monday forecast in Iowa's local time supply inputs. The USDA yields and IEM station observations are historical
downloads; their revisions may have been published after the date of a forecast.
"""

from datetime import date
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import pandas as pd

EXAMPLE = Path(__file__).with_name("example")
ARCHIVE = EXAMPLE / "story_county_weather_models.zip"
STATION_COLUMNS = {"tmean_f": "station_tmean_c", "tmax_mean_f": "station_tmax_mean_c"}
EXTRA_STATION_COLUMNS = [
    "precip_recent_mm", "precip_summer_mm", "tmax_summer_c", "tmean_summer_c",
]


def station_weeks(monthly):
    from features import AUDIT_COLUMNS, FEATURE_COLUMNS

    if monthly.duplicated(["year", "month"]).any():
        raise ValueError("Duplicate station month in the weather CSV.")
    rows = []
    for year, records in monthly.groupby("year", sort=True):
        season = records.set_index("month")
        for week in range(18, 43):
            monday = pd.Timestamp(date.fromisocalendar(year, week, 1), tz="UTC")
            # At 00:00 UTC on the first of a month, the previous month is still
            # in progress in Iowa. Its completed monthly total is unavailable.
            local_month = monday.tz_convert("America/Chicago").month
            completed = season.reindex(range(4, local_month))
            row = {"county_fips": "19169", "year": year, "week": week, "as_of_date": monday,
                   **dict.fromkeys([*FEATURE_COLUMNS, *STATION_COLUMNS.values(), *EXTRA_STATION_COLUMNS], np.nan),
                   **dict.fromkeys(AUDIT_COLUMNS, pd.NaT)}
            if not completed.empty:
                if completed.iloc[-1].notna().any():
                    row["weather_date_max"] = pd.Timestamp(year, local_month, 1, tz="UTC") - pd.Timedelta(days=1)
                rain = completed.precip_in
                row["precip_cum_mm"] = rain.sum(min_count=len(rain)) * 25.4
                if pd.notna(rain.iloc[-1]):
                    row["precip_recent_mm"] = float(rain.iloc[-1] * 25.4)
                spring = completed.loc[completed.index.isin([4, 5]), "precip_in"]
                if len(spring) and spring.notna().all():
                    row["precip_spring_mm"] = float(spring.sum() * 25.4)
                summer = completed.loc[completed.index.isin([6, 7, 8])]
                if not summer.empty:
                    if summer["precip_in"].notna().all():
                        row["precip_summer_mm"] = float(summer["precip_in"].sum() * 25.4)
                    if "tmax_mean_f" in summer and summer["tmax_mean_f"].notna().any():
                        row["tmax_summer_c"] = float((summer["tmax_mean_f"].mean() - 32.0) * 5.0 / 9.0)
                    if "tmean_f" in summer and summer["tmean_f"].notna().any():
                        row["tmean_summer_c"] = float((summer["tmean_f"].mean() - 32.0) * 5.0 / 9.0)
                for source, output in STATION_COLUMNS.items():
                    if source in completed and pd.notna(completed[source].iloc[-1]):
                        row[output] = float((completed[source].iloc[-1] - 32.0) * 5.0 / 9.0)
            rows.append(row)
    features = pd.DataFrame(rows)
    for col in AUDIT_COLUMNS:
        features[col] = pd.to_datetime(features[col], utc=True)
    return features


def rebuild():
    from features import atomic_path
    from train import QUANTILES, print_benchmarks, walk_forward

    monthly = pd.read_csv(EXAMPLE / "ames_monthly_weather.csv")
    yields = pd.read_csv(EXAMPLE / "story_county_yields.csv").assign(county_fips="19169")
    features = station_weeks(monthly)
    candidates = ["precip_cum_mm", "precip_spring_mm", *EXTRA_STATION_COLUMNS, *STATION_COLUMNS.values()]
    inputs = ["week", *(c for c in candidates if features[c].notna().any())]
    forecasts, bundle, full_scores = walk_forward(features, yields, inputs=inputs)
    forecasts = forecasts.loc[forecasts.year.between(2005, 2024)]
    print_benchmarks(full_scores.loc[full_scores.year.between(2005, 2024)])

    keys = ["county_fips", "year", "week"]
    scores = forecasts.merge(bundle["ridge_oos"][[*keys, "ridge_bpa"]], on=keys, validate="one_to_one")
    scores = scores.merge(bundle["clim_oos"][[*keys, "clim_p10_bpa", "clim_p90_bpa"]], on=keys, validate="one_to_one")
    with atomic_path(ARCHIVE) as temporary, ZipFile(temporary, "w") as archive:
        def write(name, text):
            archive.writestr(ZipInfo(name), text, compress_type=ZIP_DEFLATED)

        write("features.csv", features.loc[features.year.between(2005, 2024)].to_csv(index=False))
        write("predictions.csv", scores.to_csv(index=False))
        for year in sorted(forecasts.year.unique()):
            fold = bundle["folds"][int(year)]
            meta = {
                "normalizer": fold["normalizer"],
                "clim_bounds": fold["clim_bounds"],
                "stages": {},
            }
            for st_id, st in fold["stages"].items():
                meta["stages"][str(st_id)] = {
                    "columns": st["columns"], "shrink": st["shrink"], "adj": st["adj"],
                }
                for quantile, model in zip(QUANTILES, st["quantiles"]):
                    write(f"{year}/stage{st_id}/p{int(100 * quantile)}.txt", model.booster_.model_to_string())
            write(f"{year}/meta.json", json.dumps(meta))


def load_example():
    """Read the saved inputs, forecasts and native LightGBM model text."""
    from lightgbm import Booster
    from features import AUDIT_COLUMNS
    from train import OUTPUTS, QUANTILES

    csv_options = {"dtype": {"county_fips": str}, "float_precision": "round_trip", "parse_dates": ["as_of_date"]}
    with ZipFile(ARCHIVE) as archive:
        with archive.open("features.csv") as source:
            features = pd.read_csv(source, **csv_options)
        for col in AUDIT_COLUMNS:
            features[col] = pd.to_datetime(features[col], utc=True)
        with archive.open("predictions.csv") as source:
            scores = pd.read_csv(source, **csv_options)
        folds = {}
        for year in sorted(scores.year.unique()):
            yr = int(year)
            meta = json.loads(archive.read(f"{yr}/meta.json").decode())
            stages = {}
            for st_key, st_meta in meta["stages"].items():
                models = [Booster(model_str=archive.read(f"{yr}/stage{st_key}/p{int(100 * q)}.txt").decode())
                          for q in QUANTILES]
                stages[int(st_key)] = {
                    "columns": st_meta["columns"], "quantiles": models,
                    "shrink": st_meta["shrink"], "adj": st_meta["adj"],
                }
            folds[yr] = {
                "normalizer": meta["normalizer"],
                "clim_bounds": meta["clim_bounds"],
                "stages": stages,
            }
    ridge = scores[["county_fips", "year", "week", "pred_p50_bpa", "trend_yield_bpa", "ridge_bpa"]].copy()
    clim = scores[["county_fips", "year", "week", "clim_p10_bpa", "trend_yield_bpa", "clim_p90_bpa"]].copy()
    return features, scores[OUTPUTS].copy(), {"folds": folds, "ridge_oos": ridge, "clim_oos": clim}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    rebuild()
