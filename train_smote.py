
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ==================================
# MEMBACA DATASET
# ==================================
BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "data" / "maternal_health_risk.csv"

df = pd.read_csv(DATASET_PATH)

fitur = [
    "Age", "SystolicBP", "DiastolicBP",
    "BS", "BodyTemp", "HeartRate"
]

X = df[fitur]
y = df["RiskLevel"]

# ==================================
# MEMBAGI DATA
# ==================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Distribusi data training sebelum SMOTE:")
print(y_train.value_counts())

# ==================================
# PIPELINE SMOTE + SVM
# ==================================
pipeline = ImbPipeline([
    ("scaler", StandardScaler()),
    ("smote", SMOTE(random_state=42)),
    ("svm", SVC())
])

parameter = {
    "smote__k_neighbors": [3, 5],
    "svm__kernel": ["rbf"],
    "svm__C": [1, 10, 100],
    "svm__gamma": ["scale", 0.01, 0.1],
    "svm__class_weight": [None, "balanced"]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=parameter,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

# ==================================
# TRAINING DAN OPTIMASI
# ==================================
print("\nMULAI OPTIMASI SVM + SMOTE...")

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

# ==================================
# EVALUASI
# ==================================
y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
macro_f1 = f1_score(
    y_test, y_pred,
    average="macro"
)

report = classification_report(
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

print("\n======================================")
print("HASIL SVM + SMOTE")
print("======================================")

print("\nDistribusi data training setelah SMOTE:")
print(
    pd.Series(
        best_model.named_steps["smote"].fit_resample(
            best_model.named_steps["scaler"].fit_transform(X_train),
            y_train
        )[1]
    ).value_counts()
)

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

# ==================================
# SIMPAN HASIL TERPISAH
# ==================================
joblib.dump(
    best_model,
    BASE_DIR / "maternal_risk_model_smote.pkl"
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
    "model_name": "SVM + SMOTE"
}

joblib.dump(
    evaluation,
    BASE_DIR / "evaluation_smote.pkl"
)

print("\nMODEL SVM + SMOTE BERHASIL DISIMPAN")
