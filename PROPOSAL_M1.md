# Proposal Project Akhir MLOps (M1)
**Topik:** Prediksi Pembatalan Reservasi Hotel (*Hotel Booking Cancellation Prediction*)

---

## 1. Identitas Kelompok
**Nama Kelompok:** Kelompok 08 (`Tubes-MLOps-08`)  
**Repositori GitHub:** `https://github.com/desmanveliushalawa/Tubes-MLOps-08`

| No | Nama | NIM | Peran |
| :-: | :--- | :--- | :--- |
| 1 | Desman Velius Halawa | `123450114` | Project Manager & DVC Lead |
| 2 | Wan Nashwa Alhasni Yuska | `123450077` | Data Engineer (DVC & Validasi Data) |
| 3 | Feby Wulandari | `123450046` | Data Analyst (EDA & Feature Engineering) |
| 4 | Gusti Putu Ferazka | `123450042` | ML Engineer (Training, MLflow, Monitoring & Retrain) |
| 5 | Arini Putri Elendra | `123450069` | Deploy, QA & Docs Lead (FastAPI, Docker, CI/CD) |

---

## 2. Rumusan Masalah & Pengguna Model
- **Rumusan Masalah:** Tingginya tingkat pembatalan reservasi hotel (*booking cancellation*) menyebabkan kamar kosong yang tidak terjual (*revenue loss*) atau kesalahan perencanaan kapasitas. Dibutuhkan sistem *machine learning* *end-to-end* yang dapat memprediksi probabilitas pembatalan setiap reservasi secara otomatis sebelum tanggal kedatangan (`is_canceled`: `1` = batal, `0` = tidak batal), sekaligus memantau pergeseran pola data (*data drift*) dari waktu ke waktu.
- **Pengguna Model:** Tim **Revenue Management** dan **Front Office** hotel. Prediksi model digunakan sebagai pendukung keputusan untuk menentukan kuota *overbooking* yang aman, penawaran *deposit* pada segmen berisiko tinggi, dan konfirmasi ulang tamu (bukan untuk penolakan otomatis tanpa verifikasi staf).

---

## 3. Dataset & Rencana Simulasi Data Baru
- **Nama Dataset:** *Hotel Booking Demand*
- **Sumber:** Antonio, N., de Almeida, A., & Nunes, L. (2019), tersedia di Kaggle (`jessemostipak/hotel-booking-demand`).
- **Ukuran:** 119.390 baris × 32 kolom (data tabular reservasi *City Hotel* dan *Resort Hotel*).
- **Lisensi:** Creative Commons Attribution 4.0 (**CC BY 4.0**).
- **Mitigasi Data Leakage:** Kolom `reservation_status` dan `reservation_status_date` dibuang sebelum proses training karena baru diketahui setelah status pembatalan terjadi.
- **Rencana Simulasi Data Baru (Berbasis Waktu):**
  - **Data v1 (`2015–2016`):** Digunakan untuk pengembangan model awal (`train` / `val` / `test` dengan `random_state: 42`, `val_size: 0.2`, `test_size: 0.2`).
  - **Batch Data Baru (`2017`):** Ditahan (*held-out*) sebagai simulasi data produksi bulan/tahun berikutnya untuk pengujian **data drift (K6)** dan pemicu **retraining model v2 (K7)**.
  - Seluruh dataset dilacak versinya menggunakan **DVC** (`data/raw/hotel_bookings.csv.dvc`) dengan remote storage Google Drive dan divalidasi skemanya menggunakan **Pandera**.

---

## 4. Metrik Evaluasi Utama & Ambang Promosi Model
- **Metrik Utama:** **F1-Score** pada kelas positif (`is_canceled = 1`), karena distribusi kelas tidak seimbang (*imbalanced*) dan biaya kesalahan prediksi seimbang antara *false negative* (kamar kosong tak terduga) dan *false positive* (overbooking berlebih). Metrik pendukung yang turut dicatat di MLflow: *ROC-AUC*, *Precision*, *Recall*, dan *Accuracy*.
- **Ambang Minimum Promosi (`@champion`):**
  - Model kandidat harus mencapai **F1-Score ≥ 0.78** pada data uji (*test set*).
  - Pada siklus *re-development* (`v2`), model `@challenger` hanya dipromosikan menjadi `@champion` jika lolos ambang minimum **dan** memiliki F1-Score lebih tinggi daripada model `@champion` aktif (`must_beat_champion: true`).
- **Aturan Pemicu Retraining:** Retraining dijalankan apabila laporan **Evidently** mendeteksi *data drift* signifikan (mis. *PSI* > 0.2 atau *dataset drift* terdeteksi) atau performa F1-Score pada batch baru turun > 0.05 poin.

---

## 5. Rencana Arsitektur Pipeline
Siklus MLOps dibangun *end-to-end* dengan alur sebagai berikut:

```mermaid
flowchart LR
    A["Data Mentah (2015-2017)<br/>DVC + Pandera"] --> B["Preprocessing & Split<br/>2015-16 (v1) | 2017 (Batch Baru)"]
    B --> C["Eksperimen & Tuning<br/>3+ Algo + Optuna + MLflow"]
    C --> D["MLflow Model Registry<br/>Alias: @champion / @challenger"]
    D --> E["Serving & Container<br/>FastAPI (/health, /predict) + Docker"]
    E --> F["Logging Prediksi & Monitoring<br/>Evidently Drift & Performa"]
    F -- "Drift / F1 Turun" --> G["Retraining v2<br/>Bandingkan v1 vs v2"]
    G -- "F1 >= 0.78 & > v1" --> D
    H["GitHub Actions CI/CD<br/>Ruff + Pytest + Docker Build"] -. "Validasi Setiap Push/PR" .-> E
```

**Ringkasan Stack Tools:**
- **Versioning & Pipeline:** Git + GitHub, DVC (`dvc.yaml`, Google Drive remote), Pandera
- **Eksperimen & Registry:** Scikit-learn, XGBoost, Optuna (*nested runs*), MLflow Tracking & Model Registry
- **Serving & Container:** FastAPI, Pydantic, Docker & Docker Compose
- **CI/CD & QA:** GitHub Actions, `ruff`, `pytest` (unit, model, API `TestClient`)
- **Monitoring:** Evidently AI (laporan HTML/JSON di `reports/`)
