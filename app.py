
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==================================
# KONFIGURASI
# ==================================
st.set_page_config(
    page_title="MaternalCare",
    page_icon="🤰",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "maternal_health_risk.csv"
MODEL_PATH = BASE_DIR / "maternal_risk_model_rf.pkl"
EVAL_PATH = BASE_DIR / "evaluation_rf.pkl"

if not DATA_PATH.exists():
    st.error("Dataset tidak ditemukan. Periksa folder data.")
    st.stop()

if not MODEL_PATH.exists():
    st.error("Model Random Forest tidak ditemukan.")
    st.stop()

if not EVAL_PATH.exists():
    st.error("File evaluasi Random Forest tidak ditemukan.")
    st.stop()

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)
evaluation = joblib.load(EVAL_PATH)

fitur = [
    "Age", "SystolicBP", "DiastolicBP",
    "BS", "BodyTemp", "HeartRate"
]

label_map = {
    "low risk": "Risiko Rendah",
    "mid risk": "Risiko Sedang",
    "high risk": "Risiko Tinggi"
}

# ==================================
# NILAI EVALUASI MODEL
# ==================================
accuracy = evaluation.get("accuracy")
macro_f1 = evaluation.get("macro_f1")

report = evaluation.get("classification_report", {})

# ==================================
# DESAIN DASHBOARD
# ==================================
st.markdown("""
<style>
.stApp {
    background: #f5f6fc;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #25245b, #514b91);
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #29265f;
}

.subtitle {
    color: #77758e;
    font-size: 15px;
}

.metric-card {
    background: white;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #e8e7f2;
    box-shadow: 0 4px 15px rgba(40,35,90,0.05);
}

.metric-label {
    color: #77758e;
    font-size: 14px;
}

.metric-value {
    color: #29265f;
    font-size: 28px;
    font-weight: 800;
    margin-top: 5px;
}

.section-title {
    color: #29265f;
    font-size: 22px;
    font-weight: 750;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: #514b91;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #393477;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ==================================
# SIDEBAR
# ==================================
with st.sidebar:
    st.markdown("# 🤰 MaternalCare")
    st.caption("Sistem Prediksi Risiko Kehamilan")
    st.divider()

    halaman = st.radio(
        "MENU NAVIGASI",
        [
            "Dashboard",
            "Prediksi Risiko",
            "Data & Analisis",
            "Evaluasi Model",
            "Tentang Aplikasi"
        ]
    )

    st.divider()
    st.caption("Machine Learning Project")
    st.caption("Tim 4 | 2026")

# ==================================
# DASHBOARD
# ==================================
if halaman == "Dashboard":

    st.markdown(
        '<div class="main-title">Dashboard Utama</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Ringkasan data dan informasi risiko kesehatan ibu hamil.</div>',
        unsafe_allow_html=True
    )

    jumlah_data = len(df)
    jumlah_fitur = len(fitur)
    jumlah_kategori = df["RiskLevel"].nunique()

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">📊 Total Data</div>
            <div class="metric-value">{jumlah_data:,}</div>
            <div class="metric-label">Data pada dataset</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">📋 Jumlah Fitur</div>
            <div class="metric-value">{jumlah_fitur}</div>
            <div class="metric-label">Variabel prediksi</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">🧑‍🍼 Kategori Risiko</div>
            <div class="metric-value">{jumlah_kategori}</div>
            <div class="metric-label">Kelas klasifikasi</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        nilai_akurasi = (
            f"{accuracy * 100:.2f}%"
            if accuracy is not None else "-"
        )

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">🎯 Accuracy Random Forest</div>
            <div class="metric-value">{nilai_akurasi}</div>
            <div class="metric-label">Data testing</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.divider()

    kiri, kanan = st.columns([1.3, 1])

    with kiri:
        st.markdown(
            '<div class="section-title">Distribusi Tingkat Risiko</div>',
            unsafe_allow_html=True
        )

        distribusi = df["RiskLevel"].value_counts()
        st.bar_chart(distribusi)

    with kanan:
        st.markdown(
            '<div class="section-title">Persentase Risiko</div>',
            unsafe_allow_html=True
        )

        persentase = (
            df["RiskLevel"].value_counts(normalize=True) * 100
        ).round(2)

        for kategori, nilai in persentase.items():
            nama = label_map.get(kategori.lower(), kategori)
            st.write(f"**{nama} — {nilai}%**")
            st.progress(float(nilai / 100))

    st.divider()

    st.info(
        "Gunakan menu Prediksi Risiko untuk mencoba prediksi "
        "berdasarkan parameter kesehatan ibu hamil."
    )

# ==================================
# PREDIKSI RISIKO
# ==================================
elif halaman == "Prediksi Risiko":

    st.markdown(
        '<div class="main-title">Prediksi Risiko Kehamilan</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Masukkan parameter kesehatan untuk mendapatkan hasil prediksi menggunakan Random Forest Optimasi.</div>',
        unsafe_allow_html=True
    )

    st.write("")

    with st.form("form_prediksi"):

        kiri, kanan = st.columns(2)

        with kiri:
            age = st.number_input(
                "Usia (tahun)", 10, 60, 25
            )

            systolic_bp = st.number_input(
                "Tekanan Darah Sistolik", 70, 200, 120
            )

            diastolic_bp = st.number_input(
                "Tekanan Darah Diastolik", 40, 130, 80
            )

        with kanan:
            bs = st.number_input(
                "Kadar Gula Darah", 3.0, 25.0, 7.0
            )

            body_temp = st.number_input(
                "Suhu Tubuh (°C)", 35.0, 42.0, 36.5
            )

            heart_rate = st.number_input(
                "Detak Jantung (bpm)", 50, 130, 80
            )

        submit = st.form_submit_button(
            "🔍 Prediksi Sekarang",
            use_container_width=True
        )

    if submit:

        input_data = pd.DataFrame(
            [[
                age,
                systolic_bp,
                diastolic_bp,
                bs,
                body_temp,
                heart_rate
            ]],
            columns=fitur
        )

        hasil = model.predict(input_data)[0]
        hasil_lower = str(hasil).lower()

        hasil_tampil = label_map.get(
            hasil_lower, str(hasil)
        )

        st.divider()
        st.subheader("Hasil Prediksi")

        if hasil_lower == "low risk":
            st.success(f"✅ {hasil_tampil}")

        elif hasil_lower == "mid risk":
            st.warning(f"⚠️ {hasil_tampil}")

        else:
            st.error(f"🚨 {hasil_tampil}")

        st.write("**Data yang dimasukkan:**")
        st.dataframe(input_data, use_container_width=True)

        st.info(
            "Model menggunakan algoritma Random Forest "
            "dengan parameter hasil optimasi GridSearchCV."
        )

        st.warning(
            "Hasil prediksi hanya untuk keperluan pembelajaran, "
            "bukan diagnosis medis. Konsultasikan kondisi kesehatan "
            "dengan tenaga medis."
        )

# ==================================
# DATA DAN ANALISIS
# ==================================
elif halaman == "Data & Analisis":

    st.markdown(
        '<div class="main-title">Data & Analisis</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Informasi dan gambaran dataset kesehatan ibu hamil.</div>',
        unsafe_allow_html=True
    )

    st.write("")
    st.markdown("### Dataset")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()
    st.markdown("### Statistik Deskriptif")

    st.dataframe(
        df.describe().round(2),
        use_container_width=True
    )

    st.divider()
    st.markdown("### Jumlah Data per Kategori Risiko")

    st.bar_chart(df["RiskLevel"].value_counts())

    st.divider()
    st.markdown("### Informasi Dataset")

    st.write(f"Jumlah baris data: **{len(df)}**")
    st.write(f"Jumlah kolom: **{len(df.columns)}**")
    st.write(f"Jumlah data duplikat: **{df.duplicated().sum()}**")

# ==================================
# EVALUASI MODEL
# ==================================
elif halaman == "Evaluasi Model":

    st.markdown(
        '<div class="main-title">Evaluasi Model</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Hasil pengujian dan performa algoritma Random Forest Optimasi.</div>',
        unsafe_allow_html=True
    )

    accuracy_value = evaluation["accuracy"]
    macro_f1_value = evaluation["macro_f1"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Accuracy",
        f"{accuracy_value * 100:.2f}%"
    )

    c2.metric(
        "Macro F1",
        f"{macro_f1_value * 100:.2f}%"
    )

    c3.metric(
        "Data Testing",
        evaluation["test_size"]
    )

    st.divider()

    st.markdown("### Informasi Algoritma")

    st.write("**Algoritma:** Random Forest")
    st.write("**Metode optimasi:** GridSearchCV")
    st.write("**Cross Validation:** Stratified 5-Fold")

    st.write("**Parameter terbaik:**")
    st.json(evaluation["best_params"])

    st.divider()

    st.markdown("### Classification Report")

    kelas = ["high risk", "low risk", "mid risk"]

    data_report = []

    for nama in kelas:
        if nama in report:
            data_report.append({
                "Kategori": label_map.get(nama, nama),
                "Precision": round(report[nama]["precision"], 3),
                "Recall": round(report[nama]["recall"], 3),
                "F1-score": round(report[nama]["f1-score"], 3),
                "Support": report[nama]["support"]
            })

    report_df = pd.DataFrame(data_report)

    st.dataframe(
        report_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Perbandingan F1-score Setiap Kategori")

    f1_chart = report_df.set_index("Kategori")[["F1-score"]]
    st.bar_chart(f1_chart)

    st.divider()

    st.markdown("### Confusion Matrix")

    cm = evaluation["confusion_matrix"]
    classes = evaluation["classes"]

    nama_kelas = [
        label_map.get(str(k).lower(), str(k))
        for k in classes
    ]

    cm_df = pd.DataFrame(
        cm,
        index=nama_kelas,
        columns=nama_kelas
    )

    st.caption(
        "Baris menunjukkan kategori sebenarnya, sedangkan "
        "kolom menunjukkan hasil prediksi model."
    )

    st.dataframe(
        cm_df,
        use_container_width=True
    )

    st.divider()

    st.markdown("### Perbandingan Seluruh Model")

    perbandingan = pd.DataFrame({
        "Algoritma": [
            "SVM Standar",
            "SVM Optimasi",
            "SVM + SMOTE",
            "Random Forest Optimasi"
        ],
        "Accuracy (%)": [
            67.03, 63.74, 60.44, 68.13
        ],
        "Macro F1 (%)": [
            56.54, 58.49, 58.09, 58.51
        ]
    })

    st.dataframe(
        perbandingan,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Grafik Perbandingan Model")

    st.bar_chart(
        perbandingan.set_index("Algoritma")
    )

    st.info(
        "Random Forest Optimasi memperoleh Accuracy 68,13% "
        "dan Macro F1 58,51%, tertinggi di antara model yang "
        "dibandingkan pada data testing yang sama. Namun, "
        "performa klasifikasi Mid Risk masih perlu ditingkatkan."
    )

# ==================================
# TENTANG APLIKASI
# ==================================
elif halaman == "Tentang Aplikasi":

    st.markdown(
        '<div class="main-title">Tentang Aplikasi</div>',
        unsafe_allow_html=True
    )

    st.write("""
    **MaternalCare AI** merupakan aplikasi prediksi tingkat risiko
    kesehatan ibu hamil dengan memanfaatkan teknologi Machine Learning.

    Aplikasi ini menggunakan algoritma **Random Forest**
    yang telah melalui proses optimasi parameter
    menggunakan GridSearchCV.

    ### Parameter yang digunakan
    - Age: Usia ibu hamil
    - SystolicBP: Tekanan darah sistolik
    - DiastolicBP: Tekanan darah diastolik
    - BS: Kadar gula darah
    - BodyTemp: Suhu tubuh
    - HeartRate: Detak jantung

    ### Kategori hasil prediksi
    - Low Risk: Risiko Rendah
    - Mid Risk: Risiko Sedang
    - High Risk: Risiko Tinggi

    ### Teknologi
    - Python
    - Streamlit
    - Pandas
    - Joblib
    - Scikit-learn
    - Random Forest
    - GridSearchCV
    """)

    st.divider()
    st.markdown("### Anggota Tim 4")

    st.write("""
    1. Luluk Khoiriyah
    2. Fatih Maulana Alfarizi
    3. Femi Aulia Andini
    4. Arfian Nurcharisi
    """)

    st.divider()

    st.caption(
        "MaternalCare AI | Machine Learning Project | 2026"
    )
