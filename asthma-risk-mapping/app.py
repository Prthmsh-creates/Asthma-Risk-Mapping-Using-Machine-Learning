"""
Streamlit dashboard: live asthma risk for Indian cities (and anywhere else).

    streamlit run app.py
"""
import os

import altair as alt
import folium
import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from folium.plugins import HeatMap
from streamlit_folium import st_folium

from config import (CITIES, INDIAN_CITIES, DEFAULT_CITY, MODEL_PATH, REALTIME_LOG,
                    RISK_LEVELS, RISK_COLORS, RISK_ICONS, SEASON_NAMES, get_season)
from data_sources import fetch_conditions, fetch_openaq_stations, geocode, DataSourceError
from predict import RiskModel, ADVICE, append_log
from risk_rules import aqi, aqi_category

load_dotenv()
OPENAQ_KEY = os.getenv("OPENAQ_KEY")

st.set_page_config(page_title="Asthma Risk Monitor — India", page_icon="🫁", layout="wide")


# ── Cached loaders ───────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return RiskModel()


@st.cache_data(ttl=1800, show_spinner=False)
def get_city_data(lat, lon):
    return fetch_conditions([(lat, lon)], past_days=1, forecast_days=3)[0]


@st.cache_data(ttl=1800, show_spinner=False)
def get_stations(lat, lon):
    try:
        return fetch_openaq_stations(lat, lon, OPENAQ_KEY)
    except DataSourceError:
        return []


@st.cache_data(ttl=1800, show_spinner=False)
def get_overview():
    locs = [CITIES[c][:2] for c in INDIAN_CITIES]
    data = fetch_conditions(locs, past_days=0, forecast_days=1)
    rows = []
    for city, d in zip(INDIAN_CITIES, data):
        row = d["current"].to_dict()
        row.update(city=city, lat=CITIES[city][0], lon=CITIES[city][1])
        rows.append(row)
    return pd.DataFrame(rows)


@st.cache_data(ttl=86400, show_spinner=False)
def search_city(name, india_only):
    return geocode(name, country_code="IN" if india_only else None)


def with_season(df):
    df = df.copy()
    df["season"] = pd.to_datetime(df["time"]).dt.month.map(get_season)
    return df


def add_aqi(df):
    df = df.copy()
    values, dominant = aqi(df["pm25"].values, df["pm10"].values, df["no2"].values, df["o3"].values)
    df["aqi"] = np.round(np.atleast_1d(values)).astype(int)
    df["main_pollutant"] = np.atleast_1d(dominant)
    df["aqi_category"] = [aqi_category(v)[0] for v in df["aqi"]]
    return df


# ── Model check ──────────────────────────────────────────────────────
if not MODEL_PATH.exists():
    st.error("No trained model found. Run `python generate_data.py` and then `python train.py` first.")
    st.stop()
model = load_model()


# ── Sidebar: pick a city ─────────────────────────────────────────────
with st.sidebar:
    st.header("📍 Location")
    mode = st.radio("Choose by", ["City list", "Search any city"], horizontal=True)

    if mode == "City list":
        city = st.selectbox("City", list(CITIES), index=list(CITIES).index(DEFAULT_CITY))
        lat, lon = CITIES[city][:2]
    else:
        query = st.text_input("City or town name", value="Nashik")
        india_only = st.checkbox("India only", value=True)
        try:
            matches = search_city(query, india_only) if query.strip() else []
        except DataSourceError:
            matches = []
        if not matches:
            st.warning("No match found. Showing the default city.")
            city, (lat, lon) = DEFAULT_CITY, CITIES[DEFAULT_CITY][:2]
        else:
            labels = [", ".join(x for x in (m["name"], m["state"], m["country"]) if x) for m in matches]
            pick = st.selectbox("Did you mean", range(len(matches)), format_func=lambda i: labels[i])
            city, lat, lon = matches[pick]["name"], matches[pick]["lat"], matches[pick]["lon"]

    st.divider()
    if OPENAQ_KEY:
        st.success("Ground stations: on (OpenAQ)")
    else:
        st.info("Ground stations: off. Add `OPENAQ_KEY` to `.env` to use real monitoring "
                "stations for PM2.5/PM10. Everything else works without it.")

    if st.button("🔄 Refresh data"):
        st.cache_data.clear()
        st.rerun()

    with st.expander("Model details"):
        st.write(f"**{model.name}**, trained {model.info['trained_at']}")
        t = model.info["test"]
        st.write(f"Test accuracy {t['accuracy']:.1%} · macro-F1 {t['macro_f1']:.3f} · "
                 f"High-risk recall {t['high_recall']:.1%}")


# ── Fetch live data ──────────────────────────────────────────────────
with st.spinner(f"Fetching live data for {city}..."):
    try:
        data = get_city_data(lat, lon)
    except DataSourceError as e:
        st.error(f"Could not fetch air-quality data: {e}")
        st.stop()
    stations = get_stations(lat, lon) if OPENAQ_KEY else []

cur = data["current"].copy()
model_pm25 = float(cur["pm25"])
pm_source = "Open-Meteo (CAMS model estimate)"
if stations:
    cur["pm25"] = float(np.median([s["pm25"] for s in stations]))
    pm10s = [s["pm10"] for s in stations if s["pm10"] is not None]
    if pm10s:
        cur["pm10"] = float(np.median(pm10s))
    pm_source = f"median of {len(stations)} ground station(s) within 25 km (OpenAQ)"

season = get_season(cur["time"].month)
now = model.predict_one(pm25=cur["pm25"], pm10=cur["pm10"], no2=cur["no2"], o3=cur["o3"],
                        temperature=cur["temperature"], humidity=cur["humidity"], season=season)
label, confidence = now["risk_level"], now["confidence"]
aqi_value, dominant = aqi(cur["pm25"], cur["pm10"], cur["no2"], cur["o3"])
aqi_name, aqi_color = aqi_category(aqi_value)

# Log once per city per hour (not on every click, like the old version did)
stamp = f"{cur['time']:%Y-%m-%d %H:%M}"
already = False
if REALTIME_LOG.exists():
    try:
        log_df = pd.read_csv(REALTIME_LOG)
        already = bool(((log_df["city"] == city) & (log_df["timestamp"] == stamp)).any())
    except Exception:
        pass
if not already:
    append_log({"timestamp": stamp, "city": city,
                "pm25": round(cur["pm25"], 1), "pm10": round(cur["pm10"], 1),
                "no2": round(cur["no2"], 1), "o3": round(cur["o3"], 1),
                "temperature": round(cur["temperature"], 1), "humidity": round(cur["humidity"], 1),
                "aqi": round(aqi_value), "risk_level": label, "confidence": confidence})


# ── Header + risk banner ─────────────────────────────────────────────
st.title(f"🫁 {city} — Asthma Risk Monitor")
st.caption(f"{cur['time']:%A, %d %b %Y · %H:%M} local time · {SEASON_NAMES[season]} season · "
           f"Open-Meteo air quality & weather" + (" · OpenAQ stations" if stations else ""))

color = RISK_COLORS[label]
st.markdown(
    f"""<div style="background:{color}22;border:1px solid {color};border-radius:10px;
    padding:16px 20px;margin-bottom:16px;display:flex;flex-wrap:wrap;gap:12px;
    align-items:center;justify-content:space-between;">
      <div><span style="font-size:24px;font-weight:700;color:{color};">
        {RISK_ICONS[label]} {label.upper()} RISK</span>
        <span style="font-size:14px;color:{color};margin-left:10px;">{confidence:.0f}% confidence</span></div>
      <div style="font-size:14px;">Indicative AQI (CPCB):
        <b style="background:{aqi_color};color:#111;padding:2px 8px;border-radius:6px;">
        {aqi_value:.0f} · {aqi_name}</b> &nbsp;main pollutant: <b>{dominant}</b></div>
    </div>""",
    unsafe_allow_html=True,
)

c = st.columns(6)
c[0].metric("PM2.5", f"{cur['pm25']:.0f} µg/m³", help=f"Source: {pm_source}")
c[1].metric("PM10", f"{cur['pm10']:.0f} µg/m³")
c[2].metric("NO₂", f"{cur['no2']:.0f} µg/m³")
c[3].metric("O₃", f"{cur['o3']:.0f} µg/m³")
c[4].metric("Temperature", f"{cur['temperature']:.1f} °C")
c[5].metric("Humidity", f"{cur['humidity']:.0f} %")

st.info("**What to do:** " + " ".join(ADVICE[label]))

tab_fc, tab_map, tab_india, tab_hist, tab_about = st.tabs(
    ["🕒 Next 48 hours", "🗺️ Map", "🇮🇳 India overview", "📈 History", "ℹ️ How it works"])


# ── Forecast ─────────────────────────────────────────────────────────
with tab_fc:
    fc = data["hourly"].dropna()
    fc = fc[fc["time"] >= data["now_local"]].head(48)
    if fc.empty:
        st.warning("No forecast available right now.")
    else:
        fc = with_season(fc)
        if stations and model_pm25 > 0:
            # Nudge the model forecast towards what stations measure right now
            ratio = float(np.clip(cur["pm25"] / model_pm25, 0.5, 3.0))
            fc["pm25"] *= ratio
            fc["pm10"] *= ratio
        fc = model.predict_df(fc)

        chart = alt.Chart(fc).mark_bar().encode(
            x=alt.X("time:T", title=None, axis=alt.Axis(format="%a %H:%M")),
            y=alt.Y("risk_index:Q", title="Risk index (0–100)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("risk_level:N", title="Risk",
                            scale=alt.Scale(domain=RISK_LEVELS,
                                            range=[RISK_COLORS[r] for r in RISK_LEVELS])),
            tooltip=[alt.Tooltip("time:T", format="%a %d %b %H:%M"), "risk_level", "confidence",
                     alt.Tooltip("pm25:Q", format=".0f", title="PM2.5"),
                     alt.Tooltip("temperature:Q", format=".1f", title="Temp °C"),
                     alt.Tooltip("humidity:Q", format=".0f", title="Humidity %")],
        ).properties(height=320, width="container")
        st.altair_chart(chart)

        next24 = fc.head(24)
        daytime = next24[next24["time"].dt.hour.between(6, 21)]
        col1, col2 = st.columns(2)
        col1.metric("High-risk hours in the next 24 h", int((next24["risk_level"] == "High").sum()))
        if not daytime.empty:
            best = daytime.loc[daytime["risk_index"].idxmin()]
            col2.metric("Best time to be outside (6 am–9 pm)", f"{best['time']:%a %H:%M}",
                        f"{best['risk_level']} risk", delta_color="off")
        st.caption("Forecast pollutant values come from the CAMS model via Open-Meteo"
                   + (", scaled to match current station readings." if stations else "."))


# ── Map ──────────────────────────────────────────────────────────────
with tab_map:
    m = folium.Map(location=[lat, lon], zoom_start=11, tiles="OpenStreetMap")
    if stations:
        sdf = pd.DataFrame(stations)
        sdf["pm10"] = sdf["pm10"].fillna(cur["pm10"])
        for col in ("no2", "o3", "temperature", "humidity"):
            sdf[col] = cur[col]
        sdf["season"] = season
        sdf = model.predict_df(sdf)

        if len(sdf) >= 3:   # inverse-distance-weighted shading between stations
            pts = []
            for glat in np.linspace(sdf.lat.min() - 0.03, sdf.lat.max() + 0.03, 25):
                for glon in np.linspace(sdf.lon.min() - 0.03, sdf.lon.max() + 0.03, 25):
                    w = 1 / (np.hypot(sdf.lat - glat, sdf.lon - glon) ** 2 + 1e-6)
                    pts.append([glat, glon, float((w * sdf.risk_index).sum() / w.sum()) / 100])
            HeatMap(pts, min_opacity=0.25, max_opacity=0.7, radius=30, blur=25,
                    gradient={0.2: RISK_COLORS["Low"], 0.5: RISK_COLORS["Medium"],
                              0.9: RISK_COLORS["High"]}).add_to(m)

        for _, s in sdf.iterrows():
            folium.CircleMarker(
                [s.lat, s.lon], radius=9, color="white", weight=2, fill=True,
                fill_color=RISK_COLORS[s.risk_level], fill_opacity=0.9,
                tooltip=f"{s['name']} — {s.risk_level} (PM2.5 {s.pm25:.0f})",
                popup=folium.Popup(f"<b>{s['name']}</b><br>PM2.5: {s.pm25:.0f} µg/m³<br>"
                                   f"Risk: {s.risk_level} ({s.confidence:.0f}%)<br>"
                                   f"Updated {s.updated_utc} UTC", max_width=220),
            ).add_to(m)
    else:
        folium.Circle([lat, lon], radius=8000, color=RISK_COLORS[label], fill=True,
                      fill_opacity=0.25, tooltip=f"{city}: {label} risk").add_to(m)
        folium.Marker([lat, lon], tooltip=city).add_to(m)

    st_folium(m, height=460, use_container_width=True, returned_objects=[], key=f"map_{city}")
    if stations:
        st.caption(f"{len(stations)} monitoring stations with PM2.5 updated in the last 6 hours. "
                   "Dots show the model's risk at each station; shading is interpolated between them.")
    else:
        st.caption("City-level estimate. Add an OpenAQ key to see individual monitoring stations.")


# ── India overview ───────────────────────────────────────────────────
with tab_india:
    try:
        ov = get_overview()
    except DataSourceError as e:
        st.error(f"Could not load the overview: {e}")
        ov = pd.DataFrame()
    if not ov.empty:
        ov = add_aqi(model.predict_df(with_season(ov.dropna())))
        ov = ov.sort_values("risk_index", ascending=False)

        left, right = st.columns([1, 1.2])
        with left:
            table = ov[["city", "risk_level", "aqi", "aqi_category", "main_pollutant",
                        "pm25", "temperature", "humidity"]].rename(columns={
                "city": "City", "risk_level": "Risk", "aqi": "AQI", "aqi_category": "AQI category",
                "main_pollutant": "Main", "pm25": "PM2.5", "temperature": "Temp °C",
                "humidity": "Humidity %"}).round(1)
            st.dataframe(table, hide_index=True, height=640)
        with right:
            om = folium.Map(location=[22.5, 80.0], zoom_start=4, tiles="OpenStreetMap")
            for _, r in ov.iterrows():
                folium.CircleMarker(
                    [r.lat, r.lon], radius=6 + r.risk_index / 8, color="white", weight=1.5,
                    fill=True, fill_color=RISK_COLORS[r.risk_level], fill_opacity=0.85,
                    tooltip=f"{r.city}: {r.risk_level} · AQI {r.aqi} ({r.aqi_category})",
                ).add_to(om)
            st_folium(om, height=640, use_container_width=True, returned_objects=[], key="india_map")
        st.caption("City-level values from Open-Meteo (CAMS model) for the current hour. "
                   "Bigger circle = higher risk.")


# ── History ──────────────────────────────────────────────────────────
with tab_hist:
    hist = pd.DataFrame()
    if REALTIME_LOG.exists():
        hist = pd.read_csv(REALTIME_LOG)
        hist = hist[hist["city"] == city].copy()
    if len(hist) < 2:
        st.info("History builds up as you open the dashboard or run "
                f"`python realtime.py --city \"{city}\" --interval 30`. One reading is saved per hour.")
    else:
        hist["timestamp"] = pd.to_datetime(hist["timestamp"])
        hist = hist.sort_values("timestamp").tail(200)
        scale = alt.Scale(domain=RISK_LEVELS, range=[RISK_COLORS[r] for r in RISK_LEVELS])
        line = alt.Chart(hist).mark_line(color="#999").encode(
            x=alt.X("timestamp:T", title=None), y=alt.Y("aqi:Q", title="Indicative AQI"))
        dots = alt.Chart(hist).mark_circle(size=80).encode(
            x="timestamp:T", y="aqi:Q",
            color=alt.Color("risk_level:N", title="Risk", scale=scale),
            tooltip=["timestamp:T", "risk_level", "aqi", "pm25", "temperature"])
        st.altair_chart((line + dots).properties(height=320, width="container"))
        st.dataframe(hist.sort_values("timestamp", ascending=False).head(10), hide_index=True)


# ── About ────────────────────────────────────────────────────────────
with tab_about:
    st.markdown(f"""
**Inputs.** PM2.5, PM10, NO₂, O₃, temperature, humidity and season (IMD calendar:
winter, summer, monsoon, post-monsoon). These come live from Open-Meteo for any
location; with an OpenAQ key, PM2.5/PM10 come from real ground stations instead.

**Labels.** The training data is synthetic but shaped like Indian city conditions.
Each sample is labelled with a rule built on India's National AQI (CPCB):
the worst pollutant's sub-index, plus a little for the other pollutants, plus points for
extreme heat or cold, very high or very low humidity, and the season. A score below
100 is Low, 100–200 Medium, above 200 High. CPCB's own guidance says AQI above 100
causes breathing discomfort for people with asthma.

**Model.** {model.name}, chosen by cross-validated macro-F1 out of Logistic
Regression, Random Forest and Gradient Boosting.

**Limits.** The model learns the rule, not real hospital outcomes, and the AQI
shown uses hourly values rather than CPCB's official 24-hour averages.
""")

st.divider()
st.caption("For awareness only, not medical advice. Follow your doctor's asthma action plan.")
