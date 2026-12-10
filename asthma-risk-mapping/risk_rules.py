"""
India's National Air Quality Index (CPCB) + the rule used to label training data.

The CPCB breakpoints are piecewise-linear: a concentration is mapped onto an
index between 0 and 500. The overall AQI is the worst (maximum) sub-index.
Official AQI uses 24-hour averages (8-hour for O3); we feed hourly values,
so the AQI shown in the app is "indicative", not the official CPCB figure.
"""
import numpy as np

AQI_STEPS = [0, 50, 100, 200, 300, 400, 500]

# concentration breakpoints in µg/m³, matching AQI_STEPS
BREAKPOINTS = {
    "pm25": [0, 30, 60, 90, 120, 250, 500],
    "pm10": [0, 50, 100, 250, 350, 430, 600],
    "no2":  [0, 40, 80, 180, 280, 400, 800],
    "o3":   [0, 50, 100, 168, 208, 748, 1000],
}

AQI_CATEGORIES = [
    (50,  "Good",         "#009865"),
    (100, "Satisfactory", "#a3c853"),
    (200, "Moderate",     "#fff833"),
    (300, "Poor",         "#f29c33"),
    (400, "Very Poor",    "#e93f33"),
    (501, "Severe",       "#af2d24"),
]

# Extra risk points by IMD season (see config.SEASON_NAMES)
#   Winter: cold air + temperature inversions trap smoke
#   Monsoon: damp -> mould, dust mites, viral infections
#   Post-monsoon: crop-residue smoke, festival fireworks
#   Summer: dust storms
SEASON_POINTS = {0: 20, 1: 5, 2: 15, 3: 10}

LOW_CUT, HIGH_CUT = 100, 200    # risk score thresholds


def sub_index(pollutant, conc):
    conc = np.clip(np.asarray(conc, dtype=float), 0, None)
    return np.interp(conc, BREAKPOINTS[pollutant], AQI_STEPS)   # values above the top clip to 500


def aqi(pm25, pm10, no2, o3):
    """Returns (aqi, dominant_pollutant) for scalars, or arrays of each."""
    subs = np.vstack([sub_index(p, v) for p, v in
                      (("pm25", pm25), ("pm10", pm10), ("no2", no2), ("o3", o3))])
    names = np.array(["PM2.5", "PM10", "NO₂", "O₃"])
    value = subs.max(axis=0)
    dominant = names[subs.argmax(axis=0)]
    if value.size == 1:
        return float(value[0]), str(dominant[0])
    return value, dominant


def aqi_category(value):
    for upper, name, color in AQI_CATEGORIES:
        if value <= upper:
            return name, color
    return AQI_CATEGORIES[-1][1], AQI_CATEGORIES[-1][2]


def risk_score(pm25, pm10, no2, o3, temperature, humidity, season):
    """
    Asthma risk score (roughly 0-600). Works on scalars or numpy arrays.

    Base = AQI (worst pollutant) + 10% of the other sub-indices, because
    several pollutants at once are worse than one alone.
    Then weather and season add points:
      heat >= 38°C +30, >= 34°C +15   (heat stress, ozone formation)
      cold <= 8°C +30,  <= 14°C +15   (cold air triggers bronchospasm)
      humidity >= 85% +15             (mould, dust mites)
      humidity <= 25% +10             (dry air irritates airways)
    CPCB's own health note says "Moderate" air (AQI 101-200) causes breathing
    discomfort for people with asthma, which is why 100 and 200 are the cut-offs.
    """
    subs = np.vstack([sub_index("pm25", pm25), sub_index("pm10", pm10),
                      sub_index("no2", no2), sub_index("o3", o3)])
    worst = subs.max(axis=0)
    score = worst + 0.10 * (subs.sum(axis=0) - worst)

    t = np.asarray(temperature, dtype=float)
    h = np.asarray(humidity, dtype=float)
    s = np.asarray(season)

    score = score + np.where(t >= 38, 30, np.where(t >= 34, 15, 0))
    score = score + np.where(t <= 8, 30, np.where(t <= 14, 15, 0))
    score = score + np.where(h >= 85, 15, 0) + np.where(h <= 25, 10, 0)
    score = score + np.vectorize(SEASON_POINTS.get)(s)
    return score


def label_from_score(score):
    score = np.asarray(score)
    return np.where(score < LOW_CUT, "Low", np.where(score < HIGH_CUT, "Medium", "High"))
