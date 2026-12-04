import os

DATA_PATH = "data/maternal_health_risk.csv"

def cek_dataset():
    if not os.path.exists(DATA_PATH):
        print(f"File {DATA_PATH} tidak ditemukan.")
        print("Salin file 'Maternal Health Risk Data Set.csv' dari ZIP ke folder data/ terlebih dahulu.")
        return False
    print(f"Dataset tersedia: {DATA_PATH}")
    return True

if __name__ == "__main__":
    cek_dataset()
