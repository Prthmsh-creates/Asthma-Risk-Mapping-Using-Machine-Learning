"""
Generates a synthetic training set that looks like Indian city conditions.

Instead of uniform random numbers, values depend on the season (IMD calendar):
winter is cold and smoggy, monsoon is humid and clean, summer is hot and dusty.
A slice of very clean samples is mixed in so the model also sees
cleaner cities (Bengaluru on a good day, Tokyo).

Labels come from risk_rules.risk_score, which is built on India's CPCB AQI,
with fixed thresholds (not percentiles), so "High" always means the same thing.
"""
import numpy as np
import pandas as pd

from config import SYNTHETIC_CSV, get_season, SEASON_NAMES
from risk_rules import risk_score, label_from_score

rng = np.random.default_rng(42)
N = 6000

month  = rng.integers(1, 13, N)
season = np.array([get_season(m) for m in month])

#                         Winter Summer Monsoon Post-monsoon
temp_mean   = np.array([   18,    33,     28,       25])[season]
temp_sd     = np.array([    6,     5,      3,        4])[season]
hum_mean    = np.array([   55,    40,     82,       62])[season]
hum_sd      = np.array([   15,    15,      8,       12])[season]
pm_factor   = np.array([  1.8,   1.0,   0.45,      1.5])[season]
o3_factor   = np.array([  0.9,   1.4,    0.7,      1.0])[season]
dust_ratio  = np.array([  1.7,   2.3,    1.6,      1.8])[season]   # PM10 / PM2.5

temperature = np.clip(rng.normal(temp_mean, temp_sd), 0, 48)
humidity    = np.clip(rng.normal(hum_mean, hum_sd), 10, 100)

# How polluted the "city" is for this sample: mostly Indian-city levels,
# 15% clean-city levels
city_base = np.where(rng.random(N) < 0.15,
                     rng.lognormal(np.log(10), 0.5, N),
                     rng.lognormal(np.log(45), 0.75, N))

pm25 = np.clip(city_base * pm_factor, 2, 500)
pm10 = np.clip(pm25 * rng.normal(dust_ratio, 0.3), pm25, 800)
no2  = np.clip(rng.lognormal(np.log(30), 0.6, N) * np.where(season == 0, 1.3, 1.0), 2, 300)
o3   = np.clip(rng.lognormal(np.log(45), 0.55, N) * o3_factor, 2, 400)

score  = risk_score(pm25, pm10, no2, o3, temperature, humidity, season)
score += rng.normal(0, 12, N)            # real-world messiness near the cut-offs
labels = label_from_score(score)

df = pd.DataFrame({
    "pm25": pm25.round(1), "pm10": pm10.round(1),
    "no2": no2.round(1),   "o3": o3.round(1),
    "temperature": temperature.round(1), "humidity": humidity.round(1),
    "month": month, "season": season,
    "risk_score": score.round(1), "risk_level": labels,
})
df.to_csv(SYNTHETIC_CSV, index=False)

print(f"Saved {len(df)} rows -> {SYNTHETIC_CSV}")
print("\nClass balance:")
print(df["risk_level"].value_counts().reindex(["Low", "Medium", "High"]))
print("\nMedian PM2.5 by season:")
print(df.groupby(df["season"].map(SEASON_NAMES))["pm25"].median().round(1))
