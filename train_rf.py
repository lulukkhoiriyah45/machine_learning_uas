
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent
df = pd.read_csv(BASE_DIR / "data" / "maternal_health_risk.csv")

fitur = [
    "Age", "SystolicBP", "DiastolicBP",
    "BS", "BodyTemp", "HeartRate"
]

X = df[fitur]
y = df["RiskLevel"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(random_state=42)

parameter = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "class_weight": [None, "balanced"]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid = GridSearchCV(
    model,
    parameter,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

print("MULAI OPTIMASI RANDOM FOREST...")
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(y_test, y_pred, average="macro")

report = classification_report(
    y_test, y_pred,
    output_dict=True,
    zero_division=0
)

cm = confusion_matrix(
    y_test, y_pred,
    labels=best_model.classes_
)

print("\n======================================")
print("HASIL RANDOM FOREST OPTIMASI")
print("======================================")

print("\nParameter terbaik:")
print(grid.best_params_)

print("\nMacro F1 Cross Validation:")
print(round(grid.best_score_ * 100, 2), "%")

print("\nAccuracy Data Testing:")
print(round(accuracy * 100, 2), "%")

print("\nMacro F1 Data Testing:")
print(round(macro_f1 * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(cm)

joblib.dump(
    best_model,
    BASE_DIR / "maternal_risk_model_rf.pkl"
)

evaluation = {
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "classification_report": report,
    "confusion_matrix": cm,
    "classes": best_model.classes_,
    "train_size": len(X_train),
    "test_size": len(X_test),
    "best_params": grid.best_params_,
    "model_name": "Random Forest Optimasi"
}

joblib.dump(
    evaluation,
    BASE_DIR / "evaluation_rf.pkl"
)

print("\nMODEL RANDOM FOREST BERHASIL DISIMPAN")
