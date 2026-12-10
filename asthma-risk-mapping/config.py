"""
Shared settings for the whole project.

Everything city-specific lives here, so adding a new city is one line in CITIES
(or just type its name in the dashboard search box).
"""
from pathlib import Path

DATA_DIR   = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

MODEL_PATH     = DATA_DIR / "model.joblib"
SYNTHETIC_CSV  = DATA_DIR / "asthma_data.csv"
REALTIME_LOG   = DATA_DIR / "realtime_log.csv"

# Features the model is trained on (order matters only for display)
NUMERIC_FEATURES     = ["pm25", "pm10", "no2", "o3", "temperature", "humidity"]
CATEGORICAL_FEATURES = ["season"]
FEATURES             = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RISK_LEVELS = ["Low", "Medium", "High"]          # always shown in this order
RISK_COLORS = {"Low": "#3d9e63", "Medium": "#d4891a", "High": "#d94f4f"}
RISK_ICONS  = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}

# Seasons follow the India Meteorological Department (IMD) calendar.
# 0 = Winter (Dec-Feb), 1 = Summer (Mar-May), 2 = Monsoon (Jun-Sep), 3 = Post-monsoon (Oct-Nov)
SEASON_NAMES = {0: "Winter", 1: "Summer", 2: "Monsoon", 3: "Post-monsoon"}


def get_season(month: int) -> int:
    if month in (12, 1, 2):
        return 0
    if month in (3, 4, 5):
        return 1
    if month in (6, 7, 8, 9):
        return 2
    return 3


# Preset cities: name -> (lat, lon, country code)
CITIES = {
    "Delhi":         (28.6139, 77.2090, "IN"),
    "Mumbai":        (19.0760, 72.8777, "IN"),
    "Pune":          (18.5204, 73.8567, "IN"),
    "Bengaluru":     (12.9716, 77.5946, "IN"),
    "Kolkata":       (22.5726, 88.3639, "IN"),
    "Chennai":       (13.0827, 80.2707, "IN"),
    "Hyderabad":     (17.3850, 78.4867, "IN"),
    "Ahmedabad":     (23.0225, 72.5714, "IN"),
    "Jaipur":        (26.9124, 75.7873, "IN"),
    "Lucknow":       (26.8467, 80.9462, "IN"),
    "Kanpur":        (26.4499, 80.3319, "IN"),
    "Patna":         (25.5941, 85.1376, "IN"),
    "Chandigarh":    (30.7333, 76.7794, "IN"),
    "Nagpur":        (21.1458, 79.0882, "IN"),
    "Bhopal":        (23.2599, 77.4126, "IN"),
    "Visakhapatnam": (17.6868, 83.2185, "IN"),
    "Guwahati":      (26.1445, 91.7362, "IN"),
    "Tokyo":         (35.6762, 139.6503, "JP"),   # original city, kept for comparison
}

INDIAN_CITIES = [c for c, v in CITIES.items() if v[2] == "IN"]
DEFAULT_CITY  = "Pune"
