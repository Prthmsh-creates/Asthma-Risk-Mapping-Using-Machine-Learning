"""
Trains and compares three models, then saves the best one.

Every model is wrapped in a scikit-learn Pipeline with its own preprocessing,
so scaling can never be applied to the wrong model at prediction time.
The best model is picked by 5-fold cross-validated macro-F1 (treats all three
risk levels equally, unlike plain accuracy).
"""
from datetime import datetime

import matplotlib
matplotlib.use("Agg")                    # save plots without opening windows
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, f1_score, recall_score, accuracy_score)

from config import (SYNTHETIC_CSV, MODEL_PATH, DATA_DIR, FEATURES,
                    NUMERIC_FEATURES, CATEGORICAL_FEATURES, RISK_LEVELS)

df = pd.read_csv(SYNTHETIC_CSV)
X, y = df[FEATURES], df["risk_level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)


def preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                            class_weight="balanced", random_state=42, n_jobs=-1),
    "Gradient Boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                                        class_weight="balanced", random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor()), ("model", clf)])
    scores = cross_validate(pipe, X_train, y_train, cv=cv,
                            scoring={"acc": "accuracy", "f1": "f1_macro"})
    results[name] = {"pipe": pipe,
                     "cv_acc": scores["test_acc"].mean(),
                     "cv_f1": scores["test_f1"].mean(),
                     "cv_f1_std": scores["test_f1"].std()}
    print(f"{name:20}  CV accuracy {results[name]['cv_acc']:.3f}   "
          f"CV macro-F1 {results[name]['cv_f1']:.3f} ± {results[name]['cv_f1_std']:.3f}")

best_name = max(results, key=lambda n: results[n]["cv_f1"])
best = results[best_name]["pipe"].fit(X_train, y_train)
preds = best.predict(X_test)

test_metrics = {
    "accuracy":    accuracy_score(y_test, preds),
    "macro_f1":    f1_score(y_test, preds, average="macro"),
    "high_recall": recall_score(y_test, preds, labels=["High"], average="macro"),
}
print(f"\nBest model: {best_name}")
print(f"Held-out test -> accuracy {test_metrics['accuracy']:.3f}, "
      f"macro-F1 {test_metrics['macro_f1']:.3f}, High-risk recall {test_metrics['high_recall']:.3f}\n")
print(classification_report(y_test, preds, labels=RISK_LEVELS))

# Plot: model comparison
names = list(results)
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(len(names))
ax.bar(x - 0.2, [results[n]["cv_acc"] for n in names], 0.4, label="Accuracy", color="#4C72B0")
ax.bar(x + 0.2, [results[n]["cv_f1"] for n in names], 0.4, label="Macro-F1", color="#55A868")
for i, n in enumerate(names):
    ax.text(i + 0.2, results[n]["cv_f1"] + 0.005, f"{results[n]['cv_f1']:.3f}", ha="center", fontsize=9)
ax.set_xticks(x, names)
ax.set_ylim(0.5, 1.0)
ax.set_title("Model comparison (5-fold CV)")
ax.legend()
fig.tight_layout()
fig.savefig(DATA_DIR / "plot_model_comparison.png", dpi=120)

# Plot: confusion matrix in Low -> Medium -> High order
cm = confusion_matrix(y_test, preds, labels=RISK_LEVELS)
fig, ax = plt.subplots(figsize=(5.5, 5))
ConfusionMatrixDisplay(cm, display_labels=RISK_LEVELS).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Confusion matrix — {best_name}")
fig.tight_layout()
fig.savefig(DATA_DIR / "plot_confusion_matrix.png", dpi=120)

# Plot: permutation importance (works for any model type)
imp = permutation_importance(best, X_test, y_test, n_repeats=8, random_state=42,
                             scoring="f1_macro", n_jobs=-1)
order = np.argsort(imp.importances_mean)
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(np.array(FEATURES)[order], imp.importances_mean[order],
        xerr=imp.importances_std[order], color="#4C72B0")
ax.set_xlabel("Drop in macro-F1 when the feature is shuffled")
ax.set_title(f"Feature importance — {best_name}")
fig.tight_layout()
fig.savefig(DATA_DIR / "plot_feature_importance.png", dpi=120)

joblib.dump({
    "pipeline": best,
    "model_name": best_name,
    "features": FEATURES,
    "classes": list(best.classes_),
    "cv": {n: {k: round(v, 4) for k, v in r.items() if k != "pipe"} for n, r in results.items()},
    "test": {k: round(v, 4) for k, v in test_metrics.items()},
    "trained_at": datetime.now().isoformat(timespec="seconds"),
}, MODEL_PATH)

print(f"Saved model -> {MODEL_PATH}")
print("Saved plots -> data/plot_model_comparison.png, plot_confusion_matrix.png, plot_feature_importance.png")
