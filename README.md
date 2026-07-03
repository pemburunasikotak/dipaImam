# Deteksi Anomali Emisi Gas Buang Kapal Menggunakan Random Forest

Proyek penelitian Machine Learning ini bertujuan untuk mendeteksi kondisi emisi gas buang kapal (apakah berkategori **Normal** atau **Anomali**) berdasarkan parameter aliran bahan bakar (fuel flow rate) dan torsi main engine (torsi mesin utama) menggunakan algoritma **Random Forest Classifier**.

---

## 📌 Deskripsi Penelitian

Emisi gas buang kapal merupakan salah satu indikator penting dari kesehatan mesin dan tingkat kepatuhan terhadap regulasi lingkungan maritim (seperti regulasi IMO Tier III). Anomali pada emisi gas buang sering kali disebabkan oleh:
1. Ketidaksempurnaan pembakaran (misal: rasio bahan bakar terlalu tinggi).
2. Kerusakan sistem pendingin mesin (menyebabkan temperatur gas buang melonjak).
3. Overload mekanis pada torsi main engine.

Proyek ini mendeteksi kondisi tersebut secara otomatis menggunakan data operasional real-time mesin kapal melalui pendekatan pemodelan prediktif berbasis data.

### Parameter Operasional (Fitur):
* **flow_rate**: Aliran bahan bakar (liter/jam)
* **torque**: Torsi mesin utama (Nm)
* **rpm**: Putaran mesin per menit (rpm)
* **engine_load**: Beban operasional mesin (%)
* **exhaust_temp**: Temperatur gas buang (°C)

---

## 🏗️ Arsitektur Sistem

```text
ship-emission-anomaly/
│
├── data/
│   └── engine_data.csv        # Dataset operasional kapal (1000 record)
│
├── model/
│   ├── rf_model.pkl           # Model Random Forest yang telah dilatih
│   ├── scaler.pkl             # Scaler normalisasi StandardScaler
│   ├── confusion_matrix.png   # Grafik evaluasi confusion matrix
│   └── feature_importance.png # Grafik evaluasi feature importance
│
├── src/
│   ├── generate_data.py       # Script pembuat data dummy realistis
│   ├── preprocess.py          # Modul pembersih & normalisasi data
│   ├── train.py               # Script pelatihan & evaluasi model
│   ├── predict.py             # Script CLI prediksi data baru
│   └── evaluation.py          # Modul pembantu visualisasi & metrik
│
├── dashboard/
│   └── app.py                 # Dashboard visual Streamlit & Plotly
│
└── requirements.txt           # File dependensi Python
```

---

## 🚀 Panduan Instalasi dan Menjalankan Proyek

### 1. Prasyarat
Pastikan Anda telah menginstal **Python 3.11+** di sistem Anda.

### 2. Setup Environment
Cloning atau masuk ke folder proyek dan buat virtual environment:

```bash
# Masuk ke direktori proyek
cd rendomForesImam

# Membuat virtual environment
python3 -m venv .venv

# Mengaktifkan virtual environment
# Pada macOS/Linux:
source .venv/bin/activate
# Pada Windows:
.venv\Scripts\activate
```

### 3. Instal Dependensi
Pasang semua pustaka Python yang dibutuhkan:

```bash
pip install -r requirements.txt
```

### 4. Pelatihan Model (Training)
Jalankan script training untuk memproses data, melatih model Random Forest, menghasilkan metrik evaluasi, dan menyimpan model:

```bash
python src/train.py
```
*Catatan: Jika file `data/engine_data.csv` belum ada, script ini secara otomatis akan menjalankan generator data dummy terlebih dahulu.*

### 5. Prediksi Data Baru (CLI)
Anda dapat menguji model secara interaktif melalui terminal dengan perintah:

```bash
python src/predict.py
```
Atau dengan memberikan argumen langsung:
```bash
python src/predict.py --flow_rate 120 --torque 450 --rpm 850 --engine_load 70 --exhaust_temp 320
```

### 6. Menjalankan Dashboard Monitoring (Streamlit)
Untuk membuka dashboard monitoring berbasis web yang interaktif, jalankan perintah berikut:

```bash
streamlit run dashboard/app.py
```
Aplikasi web otomatis terbuka di browser Anda, biasanya pada alamat `http://localhost:8501`.

---

## 📊 Hasil Evaluasi Model
Setelah Anda menjalankan proses training, Anda dapat melihat hasil evaluasi metrik akurasi, presisi, recall, dan f1-score di terminal. Visualisasi grafik matriks kebingungan (confusion matrix) dan tingkat kepentingan fitur (feature importance) akan tersimpan di dalam folder `model/`.
# dipaImam



# Catatan 
Tambah Threshhold untuk normalisasi data menggunakan metode min-max dengan range 0-1
Tambah Statistik deskripsi dataset (MIN, MAX, Mean, STD)
Buat Jumlah Total, Cleaning data, Jumlah Training, Jumlah Testing, Jumlah Data Normal, Jumlah Data Anomali
Untuk metric gunakan confusion matrix, precision, recall, f1 score, dan roc auc