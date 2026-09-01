# 🚢 Analisis dan Pembahasan Deteksi Anomali Emisi Kapal

Dokumen ini menyajikan analisis mendalam mengenai deteksi anomali pada sistem bahan bakar dan emisi Main Engine (ME) kapal. Kami membahas hasil pemodelan Machine Learning (ML) serta mengaitkannya dengan prinsip fisika dan teknik mesin perkapalan.

---

## 🛠️ 1. Domain Teknik Perkapalan & Mesin (Marine Engineering)

Dalam operasional kapal niaga, Main Engine (ME) adalah konsumen bahan bakar utama. Memahami hubungan antar-parameter sirkuit bahan bakar bukan sekadar persoalan angka, melainkan menyangkut efisiensi termal dan keselamatan kapal.

### A. Net Fuel Consumption (Konsumsi Bahan Bakar Bersih)
Formula dasar yang kami turunkan melalui Feature Engineering adalah:
$$\text{Net Fuel Consumption} = \text{ME Supply Flow} - \text{ME Return Flow}$$
* **Mengapa penting?** Sistem bahan bakar mesin diesel kapal menggunakan sirkuit sirkulasi konstan. Pompa suplai mengirimkan bahan bakar berlebih ke mesin untuk menjaga tekanan konstan di pipa common rail / injector, dan kelebihannya dikembalikan ke tanki pencampur (mixing tank). 
* **Makna Fisik Anomali:** Jika selisih (`net_fuel_consumption`) tiba-tiba sangat rendah atau mendekati nol sementara mesin dilaporkan berjalan, ini merupakan indikasi langsung dari pemutusan aliran daya, katup bypass yang bocor, atau pembacaan sensor aliran (flow meter) yang tidak kalibrasi. Sebaliknya, selisih suplai-kembali yang terlalu tinggi tanpa peningkatan beban mesin mengindikasikan **kebocoran eksternal (fuel leakage)** di sirkuit suplai.

### B. Temperature Difference (Deviasi Suhu Bahan Bakar)
$$\text{Temp Difference} = \text{ME Return Temp} - \text{ME Supply Temp}$$
* **Mengapa penting?** Bahan bakar (khususnya Heavy Fuel Oil / HFO) dipanaskan hingga suhu ~120°C-135°C agar viskositasnya turun ke rentang yang tepat sebelum diinjeksikan (~10-15 cSt).
* **Makna Fisik Anomali:** Saat bahan bakar melewati sirkuit mesin yang sangat panas, suhu aliran balik biasanya akan meningkat beberapa derajat celcius (`temp_difference` positif kecil, sekitar 2°C hingga 6°C) karena menyerap panas blok silinder. 
* Jika terjadi malafungsi pada sistem pendingin injektor atau terjadi pembakaran tidak sempurna yang merambat ke area sirkulasi balik, suhu balik akan melonjak tajam (overheating). Sebaliknya, jika suhu return lebih dingin secara drastis dibandingkan suplai (`temp_difference` negatif besar), ini mengindikasikan adanya bypass bahan bakar dingin secara tidak wajar atau masuknya air laut dari penukar panas pendingin (cooler leak).

### C. Speed Through Water (Kecepatan Relatif terhadap Air)
* **Hubungan Daya dan Kecepatan (Propeller Law):**
  Dalam hidrodinamika perkapalan, daya mesin yang dibutuhkan ($P$) berbanding lurus dengan pangkat tiga dari kecepatan kapal ($v$):
  $$P \propto v^3$$
  Artinya, untuk menaikkan kecepatan sedikit saja, konsumsi bahan bakar bersih akan melonjak kubik.
* **Makna Fisik Anomali:** Anomali didefinisikan ketika kecepatan kapal turun di bawah **12 knot** secara tidak proporsional dengan konsumsi bahan bakar dan suhu mesin yang tetap tinggi. Dalam operasi normal, pada kecepatan rendah mesin seharusnya berada pada beban rendah dengan konsumsi bahan bakar minimal. Ketidakcocokan ini mengindikasikan adanya hambatan mekanis, slip propeller yang besar (misalnya akibat baling-baling terlilit sampah/jaring, lambung kapal mengalami kotoran biologis / fouling yang ekstrem), atau kapal sedang melawan arus/badai yang sangat kuat.

---

## 💻 2. Perbandingan Performa Algoritma Machine Learning

Kami menguji dan membandingkan 3 algoritma klasifikasi pada data uji (testing set) yang berjumlah **138.133 baris**:

| Metrik Evaluasi | Random Forest (Best) | Decision Tree | Logistic Regression |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **100.00%** | **100.00%** | 99.93% |
| **Precision** | **100.00%** | **100.00%** | 100.00% |
| **Recall** | **100.00%** | **100.00%** | 99.76% |
| **F1-Score** | **100.00%** | **100.00%** | 99.88% |
| **ROC AUC** | **100.00%** | **100.00%** | 100.00% |

### Analisis Hasil:
1. **Random Forest (100.00%)**: Sangat unggul karena mampu menangkap interaksi non-linear yang kompleks antara konsumsi bahan bakar, temperatur, dan kecepatan kapal di bawah 12 knot dengan memanfaatkan agregasi multi-tree yang mengurangi variansi.
2. **Decision Tree (100.00% F1-Score)**: Menunjukkan performa sempurna pada dataset ini karena pembagian kelas yang didasarkan pada threshold kecepatan bersifat biner dan tegas.
3. **Logistic Regression (99.88% F1-Score)**: Berperforma sangat baik pada batasan baru ini, meskipun menyisakan sedikit error (95 sampel anomali salah diprediksi sebagai normal) karena keterbatasan model linear dalam memetakan batas keputusan non-linear yang ketat.

---

## 📈 3. Analisis Feature Importance (Tingkat Kepentingan Fitur)

Hasil visualisasi Feature Importance menunjukkan kontribusi masing-masing parameter terhadap prediksi model:
1. **`speed_through_water`**: Menjadi fitur paling dominan. Hal ini logis karena anomali secara eksplisit diidentifikasi dari perlambatan kapal ke kisaran 4 knot yang tidak proporsional dengan konsumsi bahan bakarnya.
2. **`net_fuel_consumption`**: Berada di posisi kedua, mengonfirmasi bahwa selisih aliran suplai dan return merupakan indikator terkuat untuk membedakan mesin mati/idle, operasi normal, dan kebocoran.
3. **`temp_difference`**: Memberikan informasi termal yang berguna untuk melokalisasi anomali sirkuit pendingin/bahan bakar.

---

## 🎯 4. Justifikasi Penentuan Threshold & Proses Labeling (Ground Truth)

Dalam penelitian ini, label *ground truth* (Normal vs Anomali) tidak diperoleh dari catatan kerusakan aktual, melainkan **didefinisikan secara statistik** (Threshold-based Labeling). Proses pelabelan mengacu pada distribusi data operasi historis.

### Metodologi Threshold
Threshold ditentukan menggunakan **Percentile 5 (P5) dan Percentile 95 (P95)** dari keseluruhan rentang data untuk masing-masing fitur utama (seperti `speed_through_water`, `me_supply_flow`, dll.).

*   **Batas Normal:** Nilai yang berada di rentang P5 hingga P95 dianggap sebagai operasi wajar (mewakili 90% frekuensi operasional standar kapal).
*   **Batas Anomali:** Nilai yang berada di bawah P5 (sangat rendah) atau di atas P95 (sangat tinggi) diklasifikasikan sebagai **Anomali**. Jika setidaknya ada satu parameter yang melanggar batas ini dalam waktu yang sama, seluruh baris observasi tersebut dilabeli sebagai *Anomali*.

### Justifikasi Penggunaan P5 dan P95
1.  **Representasi Operasi Mayoritas:** Kapal niaga umumnya berlayar dalam kondisi *steady-state* dalam durasi lama. 90% data (P5-P95) mencerminkan kondisi pelayaran konstan ini.
2.  **Menyaring Ekstrem:** Bagian ekor (tail) dari distribusi (5% teratas dan 5% terbawah) sering kali merepresentasikan kondisi transien (mesin baru menyala/mati), badai ekstrim yang melambatkan kapal drastis, sensor *glitch*, atau kerusakan/kebocoran aktual.
3.  **Pendekatan Adaptif:** Karena threshold dihitung dinamis (berdasarkan dataset yang digunakan), batas ini dapat menyesuaikan dengan perubahan musim atau rute tanpa perlu *hard-code* nilai spesifik yang bisa jadi usang.

---

## ⚠️ 5. Keterbatasan Penelitian

Walaupun model Random Forest mampu memprediksi anomali dengan akurasi yang sangat tinggi pada dataset ini, terdapat beberapa batasan yang perlu diperhatikan saat menerapkan model ini ke produksi nyata:

1.  **Ketergantungan pada Threshold Statistik:** Label anomali dihasilkan dari distribusi data (persentil), bukan dari *log maintenance* kerusakan aktual mekanis. Model hanya "mempelajari" kapan kondisi melenceng dari statistik normal.
2.  **Data Spesifik per Kapal (No Transfer Learning):** Model ini dilatih pada karakteristik fisik satu mesin kapal tertentu. Profil emisi dan konsumsi bahan bakar sangat spesifik untuk tiap ukuran kapal/mesin. Model ini tidak *plug-and-play* untuk armada kapal lain tanpa proses *retraining*.
3.  **Diagnosis Akar Masalah (Root-Cause):** Model saat ini bersifat *binary classification* (Normal/Anomali umum) dan tidak mengidentifikasi akar masalah spesifik secara otomatis (misalnya: "Bocor Fuel Pump", "Injector Kotor", atau "Lambung Kotor"). Diperlukan integrasi model prediktif multikelas atau diagnostik pakar untuk *root-cause analysis*.
