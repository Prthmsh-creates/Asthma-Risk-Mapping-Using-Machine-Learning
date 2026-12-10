"""
All network calls live here.

Open-Meteo (no API key, works for any coordinates on Earth):
  - air quality: PM2.5, PM10, NO2, O3 (hourly, past day + 3-day forecast)
  - weather:     temperature, relative humidity (real measurements/forecast,
                 replaces the old NOAA call + guessed humidity)
  - geocoding:   turn "Nashik" into coordinates
  - archive:     historical weather for building a real dataset

OpenAQ (optional, needs a free key in .env as OPENAQ_KEY):
  - finds real ground monitoring stations near the city (CPCB stations in India)
    automatically, so there are no hard-coded station IDs any more.
"""
import math
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

AQ_URL      = "https://air-quality-api.open-meteo.com/v1/air-quality"
WX_URL      = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
GEO_URL     = "https://geocoding-api.open-meteo.com/v1/search"
OPENAQ_URL  = "https://api.openaq.org/v3"

AQ_VARS = {"pm2_5": "pm25", "pm10": "pm10", "nitrogen_dioxide": "no2", "ozone": "o3"}
WX_VARS = {"temperature_2m": "temperature", "relative_humidity_2m": "humidity"}


class DataSourceError(Exception):
    pass


def _get(url, params=None, headers=None, retries=2, timeout=20):
    last = None
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code == 429:                  # rate limited: wait and retry
                time.sleep(2 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            last = e
            time.sleep(1 + attempt)
    raise DataSourceError(f"{url} failed: {last}")


def _as_list(payload):
    """Open-Meteo returns a dict for one location and a list for several."""
    return payload if isinstance(payload, list) else [payload]


def _hourly_frame(block, rename):
    hourly = block.get("hourly", {})
    df = pd.DataFrame({"time": pd.to_datetime(hourly.get("time", []))})
    for src, dst in rename.items():
        df[dst] = hourly.get(src, [None] * len(df))
    return df


# ── Live conditions ──────────────────────────────────────────────────
def fetch_conditions(locations, past_days=1, forecast_days=3):
    """
    locations: list of (lat, lon). One request per API covers all of them.

    Returns a list (same order) of dicts:
      hourly   DataFrame: time (local), pm25, pm10, no2, o3, temperature, humidity
      current  Series:    the row for the current local hour
      timezone str
    """
    lats = ",".join(f"{lat:.4f}" for lat, _ in locations)
    lons = ",".join(f"{lon:.4f}" for _, lon in locations)
    common = {"latitude": lats, "longitude": lons, "timezone": "auto",
              "past_days": past_days, "forecast_days": forecast_days}

    aq = _as_list(_get(AQ_URL, {**common, "hourly": ",".join(AQ_VARS)}))
    wx = _as_list(_get(WX_URL, {**common, "hourly": ",".join(WX_VARS)}))
    if len(aq) != len(locations) or len(wx) != len(locations):
        raise DataSourceError("Open-Meteo returned an unexpected number of locations")

    out = []
    for a, w in zip(aq, wx):
        df = pd.merge(_hourly_frame(a, AQ_VARS), _hourly_frame(w, WX_VARS), on="time", how="inner")
        df = df.sort_values("time").reset_index(drop=True)
        df = df.interpolate(limit=3, limit_direction="both")   # fill small gaps only

        offset = timedelta(seconds=a.get("utc_offset_seconds", 0))
        now_local = (datetime.now(timezone.utc) + offset).replace(tzinfo=None, minute=0,
                                                                   second=0, microsecond=0)
        valid = df.dropna()
        if valid.empty:
            raise DataSourceError("No usable air-quality/weather data for this location")
        past = valid[valid["time"] <= now_local]
        current = past.iloc[-1] if not past.empty else valid.iloc[0]

        out.append({"hourly": df, "current": current,
                    "timezone": a.get("timezone", "UTC"), "now_local": now_local})
    return out


def fetch_city(lat, lon, **kw):
    return fetch_conditions([(lat, lon)], **kw)[0]


# ── Geocoding ────────────────────────────────────────────────────────
def geocode(name, country_code="IN", count=5):
    """Returns a list of dicts: name, state, country, lat, lon."""
    params = {"name": name, "count": count, "language": "en", "format": "json"}
    if country_code:
        params["countryCode"] = country_code
    results = _get(GEO_URL, params).get("results", []) or []
    return [{"name": r["name"], "state": r.get("admin1", ""), "country": r.get("country", ""),
             "lat": r["latitude"], "lon": r["longitude"]} for r in results]


# ── OpenAQ ground stations (optional) ────────────────────────────────
def _distance_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(a))


def fetch_openaq_stations(lat, lon, api_key, radius_m=25000, max_stations=10, max_age_hours=6):
    """
    Latest PM2.5 / PM10 from monitoring stations within radius_m (OpenAQ max 25 km).
    Returns a list of dicts: name, lat, lon, distance_km, pm25, pm10, updated_utc.
    Stations with no PM2.5 reading in the last max_age_hours are skipped.
    """
    if not api_key:
        return []
    headers = {"X-API-Key": api_key}
    locs = _get(f"{OPENAQ_URL}/locations", headers=headers, params={
        "coordinates": f"{lat:.4f},{lon:.4f}", "radius": radius_m, "limit": 100,
    }).get("results", [])

    candidates = []
    for loc in locs:
        sensors = {s["id"]: s["parameter"]["name"] for s in loc.get("sensors", [])}
        if "pm25" not in sensors.values():
            continue
        c = loc.get("coordinates") or {}
        if c.get("latitude") is None:
            continue
        loc["_sensors"] = sensors
        loc["_dist"] = _distance_km(lat, lon, c["latitude"], c["longitude"])
        candidates.append(loc)
    candidates.sort(key=lambda l: l["_dist"])

    cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
    stations = []
    for loc in candidates[: max_stations * 2]:            # some will be stale
        if len(stations) >= max_stations:
            break
        try:
            latest = _get(f"{OPENAQ_URL}/locations/{loc['id']}/latest",
                          headers=headers, retries=1).get("results", [])
        except DataSourceError:
            continue
        values, newest = {}, None
        for r in latest:
            param = loc["_sensors"].get(r.get("sensorsId"))
            when = pd.to_datetime((r.get("datetime") or {}).get("utc"), utc=True, errors="coerce")
            val = r.get("value")
            if param in ("pm25", "pm10") and val is not None and 0 <= val < 1000 \
                    and pd.notna(when) and when >= cutoff:
                values[param] = float(val)
                newest = max(newest, when) if newest is not None else when
        if "pm25" in values:
            stations.append({
                "name": loc.get("name") or f"Station {loc['id']}",
                "lat": loc["coordinates"]["latitude"], "lon": loc["coordinates"]["longitude"],
                "distance_km": round(loc["_dist"], 1),
                "pm25": values["pm25"], "pm10": values.get("pm10"),
                "updated_utc": newest.strftime("%Y-%m-%d %H:%M"),
            })
        time.sleep(0.2)                                    # OpenAQ allows ~60 requests/min
    return stations


# ── History (for building a real dataset) ────────────────────────────
def fetch_history(lat, lon, start_date, end_date):
    """Hourly pollutants + weather between two dates (YYYY-MM-DD), local time."""
    common = {"latitude": lat, "longitude": lon, "timezone": "auto",
              "start_date": start_date, "end_date": end_date}
    aq = _get(AQ_URL, {**common, "hourly": ",".join(AQ_VARS)}, timeout=60)
    wx = _get(ARCHIVE_URL, {**common, "hourly": ",".join(WX_VARS)}, timeout=60)
    return pd.merge(_hourly_frame(aq, AQ_VARS), _hourly_frame(wx, WX_VARS), on="time", how="inner")
