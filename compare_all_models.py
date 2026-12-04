
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

files = {
    "SVM Standar": "evaluation_results.pkl",
    "SVM + SMOTE": "evaluation_smote.pkl",
    "Random Forest Optimasi": "evaluation_rf.pkl",
}

# SVM Optimasi dan SVM Standar sebelumnya
# memiliki evaluasi yang tersimpan di file terpisah.
# Data SVM Optimasi diambil dari hasil pengujian sebelumnya.
results = [
    {
        "Model": "SVM Standar",
        "Accuracy": 67.03,
        "Macro F1": 56.54
    },
    {
        "Model": "SVM Optimasi",
        "Accuracy": 63.74,
        "Macro F1": 58.49
    },
    {
        "Model": "SVM + SMOTE",
        "Accuracy": 60.44,
        "Macro F1": 58.09
    },
    {
        "Model": "Random Forest Optimasi",
        "Accuracy": 68.13,
        "Macro F1": 58.51
    }
]

df = pd.DataFrame(results)

print("\nPERBANDINGAN SELURUH MODEL")
print("=" * 65)
print(df.to_string(index=False))

print("\nMODEL DENGAN ACCURACY TERTINGGI:")
print(df.loc[df["Accuracy"].idxmax(), "Model"])

print("\nMODEL DENGAN MACRO F1 TERTINGGI:")
print(df.loc[df["Macro F1"].idxmax(), "Model"])

df.to_csv(BASE_DIR / "perbandingan_model.csv", index=False)

print("\nFile perbandingan_model.csv berhasil disimpan.")
