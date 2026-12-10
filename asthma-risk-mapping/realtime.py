"""
Live asthma risk in the terminal, for any city.

    python realtime.py                       # default city (Pune)
    python realtime.py --city Delhi
    python realtime.py --city "Nashik"       # not in the preset list -> looked up by name
    python realtime.py --lat 19.99 --lon 73.79 --name Nashik
    python realtime.py --city Mumbai --interval 30   # repeat every 30 minutes
"""
import argparse
import os
import time
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv

from config import CITIES, DEFAULT_CITY, REALTIME_LOG, RISK_ICONS, SEASON_NAMES, get_season
from data_sources import fetch_city, fetch_openaq_stations, geocode, DataSourceError
from predict import RiskModel, ADVICE, append_log
from risk_rules import aqi, aqi_category

load_dotenv()
OPENAQ_KEY = os.getenv("OPENAQ_KEY")


def resolve_city(args):
    if args.lat is not None and args.lon is not None:
        return args.name or f"{args.lat:.2f},{args.lon:.2f}", args.lat, args.lon
    name = args.city or DEFAULT_CITY
    for preset, (lat, lon, _) in CITIES.items():
        if preset.lower() == name.lower():
            return preset, lat, lon
    matches = geocode(name, country_code=None if args.anywhere else "IN")
    if not matches:
        raise SystemExit(f"Couldn't find '{name}'. Try --lat/--lon, or --anywhere for non-Indian cities.")
    m = matches[0]
    return f"{m['name']}, {m['state']}".strip(", "), m["lat"], m["lon"]


def run_once(model, city, lat, lon):
    data = fetch_city(lat, lon)
    cur = data["current"].copy()

    # Prefer real ground stations for particulate matter when a key is set
    stations = []
    if OPENAQ_KEY:
        try:
            stations = fetch_openaq_stations(lat, lon, OPENAQ_KEY)
        except DataSourceError as e:
            print(f"  (OpenAQ unavailable: {e})")
    source = "Open-Meteo model"
    if stations:
        cur["pm25"] = float(pd.Series([s["pm25"] for s in stations]).median())
        pm10s = [s["pm10"] for s in stations if s["pm10"] is not None]
        if pm10s:
            cur["pm10"] = float(pd.Series(pm10s).median())
        source = f"median of {len(stations)} OpenAQ station(s)"

    season = get_season(cur["time"].month)
    res = model.predict_one(pm25=cur["pm25"], pm10=cur["pm10"], no2=cur["no2"], o3=cur["o3"],
                            temperature=cur["temperature"], humidity=cur["humidity"], season=season)
    index, dominant = aqi(cur["pm25"], cur["pm10"], cur["no2"], cur["o3"])
    category, _ = aqi_category(index)
    label = res["risk_level"]

    print("\n" + "═" * 50)
    print(f"  {city.upper()} — ASTHMA RISK")
    print(f"  {cur['time']:%Y-%m-%d %H:%M} local · {SEASON_NAMES[season]}")
    print("═" * 50)
    print(f"  PM2.5        {cur['pm25']:8.1f} µg/m³   ({source})")
    print(f"  PM10         {cur['pm10']:8.1f} µg/m³")
    print(f"  NO₂          {cur['no2']:8.1f} µg/m³")
    print(f"  O₃           {cur['o3']:8.1f} µg/m³")
    print(f"  Temperature  {cur['temperature']:8.1f} °C")
    print(f"  Humidity     {cur['humidity']:8.1f} %")
    print(f"  Indicative AQI (CPCB): {index:.0f} — {category} (main pollutant: {dominant})")
    print("─" * 50)
    print(f"  {RISK_ICONS[label]}  Risk: {label.upper()}   ({res['confidence']:.1f}% confident)")
    for line in ADVICE[label]:
        print("  • " + line)
    print("═" * 50)

    append_log({"timestamp": f"{cur['time']:%Y-%m-%d %H:%M}", "city": city,
                 "pm25": round(cur["pm25"], 1), "pm10": round(cur["pm10"], 1),
                 "no2": round(cur["no2"], 1), "o3": round(cur["o3"], 1),
                 "temperature": round(cur["temperature"], 1), "humidity": round(cur["humidity"], 1),
                 "aqi": round(index), "risk_level": label, "confidence": res["confidence"]})
    print(f"  Logged -> {REALTIME_LOG}\n")


def main():
    ap = argparse.ArgumentParser(description="Live asthma risk for a city")
    ap.add_argument("--city", help=f"City name (default {DEFAULT_CITY})")
    ap.add_argument("--lat", type=float)
    ap.add_argument("--lon", type=float)
    ap.add_argument("--name", help="Label to use with --lat/--lon")
    ap.add_argument("--anywhere", action="store_true", help="Search cities outside India too")
    ap.add_argument("--interval", type=int, help="Repeat every N minutes")
    args = ap.parse_args()

    model = RiskModel()
    city, lat, lon = resolve_city(args)
    print(f"Monitoring {city} ({lat:.3f}, {lon:.3f}) with {model.name}")

    while True:
        try:
            run_once(model, city, lat, lon)
        except DataSourceError as e:
            print(f"  Could not fetch data: {e}")
        if not args.interval:
            break
        print(f"  Next update in {args.interval} min (Ctrl+C to stop)")
        time.sleep(args.interval * 60)


if __name__ == "__main__":
    main()
