"""
Checks how well the model trained on synthetic data works on real city data.

    python fetch_history.py --city Delhi      # first, build data/real_delhi.csv
    python retrain.py --city Delhi

Two numbers are compared:
  1. synthetic model -> tested directly on the real days (does it generalise?)
  2. same model type trained on the real days with 5-fold CV (upper reference)
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score

from config import DATA_DIR, FEATURES, RISK_LEVELS
from predict import RiskModel

ap = argparse.ArgumentParser()
ap.add_argument("--city", default="Delhi")
args = ap.parse_args()

path = DATA_DIR / f"real_{args.city.lower().replace(' ', '_')}.csv"
if not path.exists():
    raise SystemExit(f"{path} not found. Run: python fetch_history.py --city \"{args.city}\"")

real = pd.read_csv(path)
model = RiskModel()
X, y = real[FEATURES], real["risk_level"]

preds = model.pipeline.predict(X)
transfer_acc = accuracy_score(y, preds)
transfer_f1 = f1_score(y, preds, average="macro")
print(f"Synthetic-trained {model.name} on {len(real)} real {args.city} days:")
print(f"  accuracy {transfer_acc:.3f}, macro-F1 {transfer_f1:.3f}\n")
print(classification_report(y, preds, labels=RISK_LEVELS, zero_division=0))

counts = y.value_counts()
folds = int(min(5, counts.min())) if len(counts) > 1 else 0
if folds >= 2:
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    real_f1 = cross_val_score(clone(model.pipeline), X, y, cv=cv, scoring="f1_macro").mean()
    print(f"Same model type trained on real data ({folds}-fold CV): macro-F1 {real_f1:.3f}")
else:
    real_f1 = None
    print("Only one risk class in this period, so cross-validation on real data is skipped.")

fig, ax = plt.subplots(figsize=(6, 4))
bars = {"Synthetic → real": transfer_f1}
if real_f1 is not None:
    bars["Trained on real (CV)"] = real_f1
ax.bar(list(bars), list(bars.values()), color=["#4C72B0", "#55A868"][:len(bars)], width=0.5)
for i, v in enumerate(bars.values()):
    ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="bold")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Macro-F1")
ax.set_title(f"Synthetic vs real — {args.city}")
fig.tight_layout()
out = DATA_DIR / f"plot_synthetic_vs_real_{args.city.lower().replace(' ', '_')}.png"
fig.savefig(out, dpi=120)
print(f"Saved plot -> {out}")
