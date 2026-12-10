"""
Builds a real daily dataset for one city from Open-Meteo history.
Replaces the old fetch_openaq.py + fetch_noaa.py + merge_data.py (which were Tokyo-only).

    python fetch_history.py --city Delhi
    python fetch_history.py --city Pune --days 365

Output: data/real_<city>.csv with the same columns as the synthetic data,
labelled with the same CPCB-based rule (risk_rules.py).
"""
import argparse
from datetime import date, timedelta

from config import CITIES, DATA_DIR, get_season
from data_sources import fetch_history, geocode
from risk_rules import risk_score, label_from_score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", default="Delhi")
    ap.add_argument("--days", type=int, default=365, help="How many days back (max ~1000)")
    args = ap.parse_args()

    preset = {k.lower(): k for k in CITIES}
    if args.city.lower() in preset:
        name = preset[args.city.lower()]
        lat, lon = CITIES[name][:2]
    else:
        found = geocode(args.city)
        if not found:
            raise SystemExit(f"Couldn't find {args.city}")
        name, lat, lon = found[0]["name"], found[0]["lat"], found[0]["lon"]

    end = date.today() - timedelta(days=6)            # weather archive lags about 5 days
    start = end - timedelta(days=args.days)
    print(f"Fetching {name} from {start} to {end}...")
    hourly = fetch_history(lat, lon, start.isoformat(), end.isoformat())

    daily = (hourly.set_index("time").resample("D").mean()
             .dropna().reset_index().rename(columns={"time": "date"}))
    daily["month"] = daily["date"].dt.month
    daily["season"] = daily["month"].apply(get_season)
    daily["risk_score"] = risk_score(daily.pm25, daily.pm10, daily.no2, daily.o3,
                                     daily.temperature, daily.humidity, daily.season).round(1)
    daily["risk_level"] = label_from_score(daily["risk_score"])
    num = daily.select_dtypes("number").columns
    daily[num] = daily[num].round(1)

    out = DATA_DIR / f"real_{name.lower().replace(' ', '_')}.csv"
    daily.to_csv(out, index=False)
    print(f"Saved {len(daily)} days -> {out}")
    print(daily["risk_level"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0).astype(int))


if __name__ == "__main__":
    main()
