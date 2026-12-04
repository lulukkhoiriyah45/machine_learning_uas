
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Lokasi file
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data" / "maternal_health_risk.csv"

# Membaca dataset
df = pd.read_csv(DATASET_PATH)

fitur = [
    "Age",
    "SystolicBP",
    "DiastolicBP",
    "BS",
    "BodyTemp",
    "HeartRate"
]

X = df[fitur]
y = df["RiskLevel"]

# Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Pipeline SVM
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC())
])

# Kombinasi parameter yang akan diuji
parameter = [
    {
        "svm__kernel": ["rbf"],
        "svm__C": [0.1, 1, 10, 100],
        "svm__gamma": ["scale", "auto", 0.01, 0.1, 1],
        "svm__class_weight": ["balanced", None]
    },
    {
        "svm__kernel": ["linear"],
        "svm__C": [0.1, 1, 10, 100],
        "svm__class_weight": ["balanced", None]
    }
]

# Cross validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Pencarian parameter terbaik
grid = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

print("MENCARI PARAMETER SVM TERBAIK...")
grid.fit(X_train, y_train)

# Model terbaik
best_model = grid.best_estimator_

# Evaluasi menggunakan data testing
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(
    y_test,
    y_pred,
    zero_division=0
)

report_dict = classification_report(
    y_test,
    y_pred,
    output_dict=True,
    zero_division=0
)

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=best_model.classes_
)

# Menampilkan hasil
print("\n======================================")
print("HASIL OPTIMASI ALGORITMA SVM")
print("======================================")

print("\nParameter terbaik:")
print(grid.best_params_)

print("\nMacro F1 Cross Validation:")
print(round(grid.best_score_ * 100, 2), "%")

print("\nAccuracy Data Testing:")
print(round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(cm)

# Menyimpan model
joblib.dump(
    best_model,
    BASE_DIR / "maternal_risk_model.pkl"
)

# Menyimpan hasil evaluasi
evaluation = {
    "accuracy": accuracy,
    "classification_report": report_dict,
    "confusion_matrix": cm,
    "classes": best_model.classes_,
    "train_size": len(X_train),
    "test_size": len(X_test),
    "best_params": grid.best_params_,
    "model_name": "SVM"
}

joblib.dump(
    evaluation,
    BASE_DIR / "evaluation_results.pkl"
)

print("\n======================================")
print("MODEL SVM BERHASIL DISIMPAN")
print("======================================")
