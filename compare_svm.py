
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, classification_report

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

models = {
    "SVM Standar": Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC())
    ]),

    "SVM Optimasi": Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            C=10,
            class_weight="balanced",
            gamma=0.1,
            kernel="rbf"
        ))
    ])
}

for nama, model in models.items():
    model.fit(X_train, y_train)
    prediksi = model.predict(X_test)

    print("\n================================")
    print(nama)
    print("================================")
    print("Accuracy:", round(
        accuracy_score(y_test, prediksi) * 100, 2
    ), "%")

    print("Macro F1:", round(
        f1_score(y_test, prediksi, average="macro") * 100, 2
    ), "%")

    print(classification_report(
        y_test, prediksi, zero_division=0
    ))
