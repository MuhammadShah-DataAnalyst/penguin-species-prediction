"""Predict a penguin's species from its body measurements."""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# 1. Load and check the data
df = pd.read_csv(ROOT / "data" / "penguins.csv")
print(f"Rows: {len(df)}, features: {df.shape[1] - 1}")
print("Missing values:\n" + df.isna().sum().to_string())
print(df["species"].value_counts().to_string())

X = df.drop(columns="species")
y = df["species"]

# 2. Split, keeping the class balance the same in both parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 3. Fill missing values and encode text columns (fitted on training data only)
numeric = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
categorical = ["island", "sex"]
prepare = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder()), categorical),
])

# 4. Compare two models with 5-fold cross-validation on the training data
models = {
    "Logistic Regression": make_pipeline(prepare, LogisticRegression(max_iter=1000)),
    "Random Forest": make_pipeline(prepare, RandomForestClassifier(n_estimators=300, random_state=42)),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = {}
for name, model in models.items():
    s = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    scores[name] = s.mean()
    print(f"{name}: CV accuracy = {s.mean():.4f} (+/- {s.std():.4f})")

# 5. Train the better model and test it on unseen data
best_name = max(scores, key=scores.get)
best = models[best_name].fit(X_train, y_train)
pred = best.predict(X_test)

report = (
    f"Best model: {best_name}\n"
    f"Test accuracy: {accuracy_score(y_test, pred):.4f} "
    f"({(pred == y_test).sum()} of {len(y_test)} correct)\n\n"
    + classification_report(y_test, pred)
)
print("\n" + report)
(RESULTS / "metrics.txt").write_text(report)

ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues")
plt.title(best_name)
plt.tight_layout()
plt.savefig(RESULTS / "confusion_matrix.png", dpi=150)
plt.close()

# 6. Compare both models on the same test data (the choice above used only CV)
rows = ["Model,CV accuracy,Accuracy,Precision,Recall,F1-Score"]
for name, model in models.items():
    p = model.fit(X_train, y_train).predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, p, average="macro")
    rows.append(f"{name},{scores[name]:.4f},{accuracy_score(y_test, p):.4f},"
                f"{precision:.4f},{recall:.4f},{f1:.4f}")
    ConfusionMatrixDisplay.from_predictions(y_test, p, cmap="Blues", colorbar=False)
    plt.title(name)
    plt.tight_layout()
    plt.savefig(RESULTS / f"confusion_{name.lower().replace(' ', '_')}.png", dpi=150)
    plt.close()
(RESULTS / "comparison.csv").write_text("\n".join(rows) + "\n")
print("\n".join(rows))

joblib.dump(best, RESULTS / "model.joblib")
