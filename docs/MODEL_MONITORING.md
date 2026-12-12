# Pemantauan Model — DiaPredict v1.0

Dokumen ini menjelaskan fitur, metode statistik *data drift*, dan batasan pada halaman **Pemantauan Model** (`Phase 07`).

## 1. Komponen Pemantauan

- **Status Model & Layanan Backend:** Membaca `/api/model/status`, `/api/model/metadata`, dan `/api/explain/status` secara langsung (ketersediaan model, pemuatan, versi `1.0.0`, ambang `0,55`, integritas `20` artefak, kesiapan prediksi & SHAP).
- **Statistik Aktivitas Sesi:** Membaca `useSession()` secara *real-time* (skrining individu, skrining massal, total baris dianalisis, riwayat aktif `/ 50`, laporan dibuat, dan periode waktu sesi). Tidak ada data fiktif.
- **Distribusi Hasil Prediksi:** Menghitung jumlah dan persentase prediksi positif vs negatif serta histogram skor probabilitas (5 rentang: `0–20%`, `20–40%`, `40–55%`, `55–80%`, `80–100%`) dari sesi aktif.
- **Pemantauan Karakteristik Input & Data Drift:**
  - Membandingkan input sesi aktif terhadap baseline dataset bersih (`96.146` baris dari `descriptive_statistics.csv`, `distribution_*.csv`, dan `categorical_distributions.json`).
  - **Metode:** **Population Stability Index (PSI)** menggunakan 20 bin histogram baseline dengan *epsilon smoothing* (`1e-6`) serta **Z-Shift** (`|mean_sesi - mean_baseline| / std_baseline`).
  - **Ambang sampel minimum:** Minimal `10` observasi sesi aktif agar perhitungan PSI ditampilkan.
  - **Ambang PSI:** `< 0,10` Stabil · `0,10–0,25` Perubahan Sedang · `>= 0,25` Pergeseran Signifikan.
- **Riwayat Performa Model:** Menampilkan evaluasi penelitian Google Colab (`Train`, `Validation`, `Test`) dan *empty state* jujur untuk performa pasca-deployment karena aplikasi tidak menyimpan data pasien maupun label *ground-truth*.

## 2. Batasan Penting

> *Data drift hanya menunjukkan perubahan distribusi input pengguna terhadap dataset referensi dan bukan bukti penurunan akurasi model tanpa adanya label diagnosis aktual (ground-truth) yang tervalidasi.*
