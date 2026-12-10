"""
Loads the trained model and makes predictions.

    python predict.py                 # demo cases + interactive mode
    python predict.py data/my.csv     # batch predictions for a CSV
"""
import sys

import joblib
import pandas as pd

from config import MODEL_PATH, FEATURES, RISK_LEVELS, RISK_ICONS, REALTIME_LOG, get_season

ADVICE = {
    "High":   ["Avoid outdoor exercise; stay indoors with windows closed.",
               "Keep your reliever inhaler with you.",
               "Wear a well-fitted N95 mask if you must go out."],
    "Medium": ["Limit long or heavy outdoor activity.",
               "Carry your inhaler and watch for symptoms."],
    "Low":    ["Conditions are fine for most people.",
               "Normal outdoor activity is okay."],
}


class RiskModel:
    def __init__(self, path=MODEL_PATH):
        try:
            bundle = joblib.load(path)
        except FileNotFoundError:
            raise SystemExit(f"No model at {path}. Run: python generate_data.py && python train.py")
        self.pipeline = bundle["pipeline"]
        self.name = bundle["model_name"]
        self.info = bundle

    def predict_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds risk_level, confidence and p_low/p_medium/p_high columns."""
        df = df.copy()
        if "season" not in df.columns:
            df["season"] = df["month"].apply(get_season)
        proba = pd.DataFrame(self.pipeline.predict_proba(df[FEATURES]),
                             columns=self.pipeline.classes_, index=df.index)[RISK_LEVELS]
        df["risk_level"] = proba.idxmax(axis=1)
        df["confidence"] = (proba.max(axis=1) * 100).round(1)
        df["p_low"], df["p_medium"], df["p_high"] = proba["Low"], proba["Medium"], proba["High"]
        # 0-100 index for charts: Medium counts half, High counts fully
        df["risk_index"] = ((proba["Medium"] * 0.5 + proba["High"]) * 100).round(1)
        return df

    def predict_one(self, pm25, pm10, no2, o3, temperature, humidity, month=None, season=None):
        row = {"pm25": pm25, "pm10": pm10, "no2": no2, "o3": o3,
               "temperature": temperature, "humidity": humidity,
               "season": season if season is not None else get_season(month)}
        return self.predict_df(pd.DataFrame([row])).iloc[0].to_dict()


def append_log(row: dict):
    """Appends one reading to data/realtime_log.csv (shared by realtime.py and app.py)."""
    if REALTIME_LOG.exists():
        with open(REALTIME_LOG, encoding="utf-8") as f:
            header = f.readline()
        if "city" not in header:                     # log from the old Tokyo-only version
            REALTIME_LOG.rename(REALTIME_LOG.with_name("realtime_log_old.csv"))
    pd.DataFrame([row]).to_csv(REALTIME_LOG, mode="a", header=not REALTIME_LOG.exists(),
                               index=False, encoding="utf-8")


def show(result):
    label = result["risk_level"]
    print("\n" + "─" * 44)
    print(f"  {RISK_ICONS[label]}  Asthma risk: {label.upper()}   ({result['confidence']:.1f}% confident)")
    print("─" * 44)
    for line in ADVICE[label]:
        print("  • " + line)
    print("─" * 44)


def ask(prompt, lo, hi, cast=float):
    while True:
        raw = input(f"  {prompt} [{lo}-{hi}]: ").strip()
        if raw.lower() == "q":
            raise KeyboardInterrupt
        try:
            val = cast(raw)
            if lo <= val <= hi:
                return val
        except ValueError:
            pass
        print(f"    Please enter a number between {lo} and {hi} (or q to quit)")


def interactive(model):
    print("\nEnter readings (q to quit)")
    try:
        while True:
            show(model.predict_one(
                pm25=ask("PM2.5 µg/m³", 0, 999), pm10=ask("PM10 µg/m³", 0, 999),
                no2=ask("NO₂ µg/m³", 0, 999),    o3=ask("O₃ µg/m³", 0, 999),
                temperature=ask("Temperature °C", -10, 50),
                humidity=ask("Humidity %", 0, 100),
                month=ask("Month", 1, 12, int)))
    except (KeyboardInterrupt, EOFError):
        print("\nBye!")


if __name__ == "__main__":
    model = RiskModel()
    print(f"Model: {model.name}")

    if len(sys.argv) > 1:
        path = sys.argv[1]
        out = model.predict_df(pd.read_csv(path))
        out_path = path.replace(".csv", "_predictions.csv")
        out.to_csv(out_path, index=False)
        print(f"Saved -> {out_path}")
        print(out[["pm25", "temperature", "humidity", "risk_level", "confidence"]].head(10))
        sys.exit()

    print("\nDelhi, smoggy November evening:")
    show(model.predict_one(pm25=280, pm10=420, no2=75, o3=30, temperature=17, humidity=70, month=11))
    print("\nMumbai, rainy July day:")
    show(model.predict_one(pm25=14, pm10=30, no2=20, o3=25, temperature=27, humidity=90, month=7))
    print("\nPune, December morning:")
    show(model.predict_one(pm25=75, pm10=130, no2=40, o3=35, temperature=13, humidity=55, month=12))

    interactive(model)
