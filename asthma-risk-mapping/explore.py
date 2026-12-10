"""
Quick look at the synthetic dataset. Saves plots to data/ (no pop-up windows).

    python explore.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import SYNTHETIC_CSV, DATA_DIR, NUMERIC_FEATURES, RISK_LEVELS, RISK_COLORS, SEASON_NAMES

df = pd.read_csv(SYNTHETIC_CSV)
df["season_name"] = df["season"].map(SEASON_NAMES)
palette = [RISK_COLORS[r] for r in RISK_LEVELS]

print("Shape:", df.shape)
print("\nMissing values:", int(df.isnull().sum().sum()))
print("\nSummary:\n", df[NUMERIC_FEATURES].describe().round(1))
print("\nRisk level by season (%):\n",
      (pd.crosstab(df["season_name"], df["risk_level"], normalize="index")[RISK_LEVELS] * 100).round(1))

# 1. Class balance
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df, x="risk_level", order=RISK_LEVELS, hue="risk_level",
              palette=palette, legend=False, ax=ax)
ax.set_title("Risk level distribution")
fig.tight_layout()
fig.savefig(DATA_DIR / "plot_class_distribution.png", dpi=120)

# 2. Feature distributions
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, col in zip(axes.flatten(), NUMERIC_FEATURES):
    sns.histplot(df[col], bins=40, kde=True, ax=ax, color="steelblue")
    ax.set_title(col)
fig.suptitle("Feature distributions")
fig.tight_layout()
fig.savefig(DATA_DIR / "plot_feature_distributions.png", dpi=120)

# 3. Correlation
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(df[NUMERIC_FEATURES + ["season"]].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", center=0, linewidths=0.5, ax=ax)
ax.set_title("Feature correlation")
fig.tight_layout()
fig.savefig(DATA_DIR / "plot_correlation.png", dpi=120)

# 4. Each feature by risk level
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, col in zip(axes.flatten(), NUMERIC_FEATURES):
    sns.boxplot(data=df, x="risk_level", y=col, order=RISK_LEVELS, hue="risk_level",
                palette=palette, legend=False, ax=ax)
    ax.set_title(f"{col} by risk level")
    ax.set_xlabel("")
fig.tight_layout()
fig.savefig(DATA_DIR / "plot_feature_vs_risk.png", dpi=120)

# 5. Seasonal pattern
fig, ax = plt.subplots(figsize=(7, 4))
order = [SEASON_NAMES[i] for i in range(4)]
sns.boxplot(data=df, x="season_name", y="pm25", order=order, color="#4C72B0", ax=ax)
ax.set_title("PM2.5 by season (IMD calendar)")
ax.set_xlabel("")
fig.tight_layout()
fig.savefig(DATA_DIR / "plot_season_pm25.png", dpi=120)

print("\nSaved plots to data/")
