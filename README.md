# Kasus A: Deteksi Penipuan Pembukaan Rekening

Model klasifikasi untuk mendeteksi pengajuan rekening fraud pada dataset **Bank Account Fraud (BAF), Base variant**, dibatasi ke `month` 0–3. Target utama: **TPR pada FPR ≤ 5%**.

## Metode

Empat keluarga model dibandingkan: Logistic Regression (baseline linear), LightGBM, XGBoost, dan CatBoost, masing-masing dengan pencarian hyperparameter kecil (dua kandidat). Logistic Regression memakai median imputation + scaling untuk fitur numerik, serta most-frequent imputation + one-hot encoding untuk fitur kategorikal. Model tree memakai class weighting untuk kelas minoritas (fraud sekitar 1%) dan penanganan kategorikal serta nilai hilang bawaan pustakanya. `month` dan `device_fraud_count` (konstan) tidak dipakai sebagai fitur.

**Alasan memilih XGBoost sebagai model tersimpan**: pada pemilihan bulan 2, XGBoost memberi TPR@FPR5% tertinggi (53,42%; imbang dengan CatBoost 53,42% tetapi unggul ROC AUC 0,8866 vs 0,8837; LightGBM 52,42%; Logistic Regression 47,33%). Histogram tree menangani 260 ribu baris latih, enam kolom kategorikal dengan native categorical split, dan nilai hilang tanpa imputasi terpisah. Bulan 3 tidak memengaruhi pilihan ini.

## Pembagian data

Evaluasi tiga tahap berurutan waktu: fit kandidat di bulan 0–1 (260.060 baris, fraud 1,037%), pilih hyperparameter dan decision threshold di bulan 2 (136.979 baris, 0,875%), lalu laporkan metrik akhir sekali di bulan 3 (150.936 baris, 0,922%) yang tidak tersentuh. Pembagian ini meniru kondisi nyata: model memberi skor pada pengajuan yang lebih baru. Bulan 3 dikeluarkan dari EDA, kosakata kategori, fit preprocessing, tuning, penentuan threshold, dan pemilihan model.

## Hasil validasi

Threshold dipilih di bulan 2 pada batas FPR 5%, lalu dibekukan sebelum evaluasi bulan 3. Metrik bulan 3 memakai threshold beku tersebut, bukan threshold baru dari data uji.

| Model               | TPR@FPR5% bulan 2 | AUC bulan 3 | TPR@FPR5% bulan 3 | TPR bulan 3 (threshold beku) | FPR bulan 3 | Precision bulan 3 |
| ------------------- | ----------------: | ----------: | ----------------: | ---------------------------: | ----------: | ----------------: |
| Logistic Regression |            47.33% |      0.8898 |            51.15% |                       62.50% |       8.08% |             6.72% |
| LightGBM            |            52.42% |      0.9078 |            55.46% |                       67.24% |       8.79% |             6.65% |
| XGBoost             |            53.42% |      0.9134 |            57.83% |                       68.68% |       8.76% |             6.80% |
| CatBoost            |            53.42% |      0.9120 |            57.18% |                       68.53% |       8.65% |             6.87% |

FPR bulan 3 melampaui 5% untuk semua model, menunjukkan drift temporal. XGBoost mempertahankan AUC dan TPR tertinggi di holdout, dengan FPR setara model tree lain; CatBoost punya precision tertinggi. Pemilihan XGBoost hanya berdasarkan bulan 2; holdout mengonfirmasi, bukan menentukan.

## Catatan

`customer_age` berpotensi menjadi atribut sensitif. Hasil ini bukan evaluasi fairness dan tidak membuktikan ketiadaan dampak berbeda antar kelompok. Dataset BAF mencatat `-1` sebagai nilai hilang pada enam fitur tertentu; notebook mengubah sentinel tersebut menjadi NaN sebelum preprocessing.


## Jalankan dan operasionalisasi

Install `requirements.txt` lalu jalankan notebook dengan akses jaringan agar KaggleHub mengunduh varian Base. Notebook menyimpan `model.pkl` dan menguji pemuatan ulang.

Layanan produksi: FastAPI `api/app/main.py` (`POST /predict` dengan `x-api-key`, `GET /health`) berjalan di VPS sebagai systemd `fraud-api` di balik nginx. MLflow tracking + Model Registry berjalan di VPS yang sama (systemd `mlflow-server`, SQLite, basic-auth, bind `127.0.0.1:5000`, akses lewat SSH tunnel). Model didaftarkan sebagai `bank-fraud-xgb@champion`; deploy versi baru = `api/pull_champion.py` → `api/export_model.py` (cek paritas) → `systemctl restart fraud-api`. Setup lengkap dan troubleshooting ada di `docs/mlflow-integration-guide.md`.

Evaluasi ulang dilakukan setelah label aktual tersedia: ukur TPR@FPR5%, FPR, precision, volume review, dan drift pada cohort temporal berlabel. Pisahkan data pemilihan threshold/retraining dari holdout evaluasi. Jangan klaim TPR/FPR dari data tanpa label atau mengubah threshold berdasarkan holdout.
