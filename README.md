## Asthma Risk Monitor — India (and anywhere else)

Predicts asthma risk (**Low / Medium / High**) for any city from live air quality and weather,
with a 48-hour forecast, a station map, and an all-India overview.
Originally built for Tokyo; now works for every Indian city with no hard-coded stations.

---


## How it works

**Inputs:** PM2.5, PM10, NO₂, O₃ (µg/m³), temperature, humidity, season.

**Labels:** Real labelled asthma data isn't public, so training data is synthetic but shaped like
Indian conditions (smoggy cold winters, clean humid monsoons, hot dusty summers).
Each row is labelled by a rule in `risk_rules.py`:

```
score = worst CPCB sub-index
      + 10% of the other sub-indices          (several pollutants at once)
      + heat (≥34 °C) or cold (≤14 °C) points
      + very humid (≥85%) or very dry (≤25%) points
      + season points (winter > monsoon > post-monsoon > summer)

score < 100 → Low,   100–200 → Medium,   ≥ 200 → High
```
The cut-offs follow CPCB's health guidance: AQI above 100 ("Moderate") causes breathing
discomfort for people with asthma.

**Models:** Logistic Regression, Random Forest and Gradient Boosting are compared with
5-fold cross-validated macro-F1; the best is saved to `data/model.joblib`.

---

## Project structure

```
config.py          cities, features, seasons, file paths
risk_rules.py      CPCB AQI + labelling rule
data_sources.py    Open-Meteo + OpenAQ API calls
generate_data.py   synthetic training data
explore.py         EDA plots
train.py           train + compare models, save the best
predict.py         load model, single/batch/interactive prediction
realtime.py        live prediction in the terminal, any city
fetch_history.py   real daily data for a city (replaces fetch_openaq/fetch_noaa/merge_data)
retrain.py         synthetic-trained model vs real city data
app.py             Streamlit dashboard
```

---

## Setup and run

1. `pip install -r requirements.txt`
2. `python generate_data.py`
3. `python train.py`
4. `streamlit run app.py`

Other commands:

- `python realtime.py --city Delhi` (add `--interval 30` to repeat every 30 minutes)
- `python predict.py` for demo cases and manual input
- `python fetch_history.py --city Pune` then `python retrain.py --city Pune` to test on real data

---

## Results (synthetic data, held-out 20%)

| Model | CV macro-F1 |
|---|---|
| Gradient Boosting | 0.910 |
| Random Forest | 0.910 |
| Logistic Regression | 0.855 |

Test accuracy 91.2%, High-risk recall 97.5%. Tree models win because the rule uses a
*maximum* and fixed thresholds, which a linear model can't represent exactly.

---

## Limitations

- The model learns an expert rule, not real hospital outcomes. Retraining on real labelled
  data (e.g. asthma ER visits) would be the next step.
- AQI here uses hourly values; official CPCB AQI uses 24-hour averages.
- Without OpenAQ, pollutant values are CAMS model estimates (~40 km resolution),
  so they show the city as a whole, not individual neighbourhoods.
- For awareness only, not medical advice.

Data: [Open-Meteo](https://open-meteo.com) (CC BY 4.0, CAMS air quality), [OpenAQ](https://openaq.org).
