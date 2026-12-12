# Analitik Dataset — DiaPredict v1.0

Dokumen ini menjelaskan sumber data, alur persiapan CRISP-DM, kamus data, dan visualisasi halaman **Analisis Dataset** (`Phase 06`).

## 1. Ringkasan dan Pembersihan Dataset

- **Sumber statistik utama:** `data/dataset/dataset_statistics.json` dan `data/dataset/descriptive_statistics.csv`.
- **Data awal:** `100.000` baris (Kelas 0: `91.500`, Kelas 1: `8.500` / `8,50%`).
- **Duplikat dihapus:** `3.854` baris.
- **Data bersih:** `96.146` baris (`0` nilai hilang / missing values, Kelas 0: `87.664` / `91,18%`, Kelas 1: `8.482` / `8,82%`).
- **Pembagian dataset (split):** Train `61.532` (`64,00%`), Validation `15.384` (`16,00%`), Test `19.230` (`20,00%`).

## 2. Sumber Visualisasi

| Bagian | Sumber Artefak | Keterangan |
| --- | --- | --- |
| Ringkasan & Split | `dataset_statistics.json`, `descriptive_statistics.csv` | Menampilkan jumlah awal, duplikat, data bersih, missing values, dan proporsi Train/Validation/Test. |
| Alur Data Preparation | `dataset_statistics.json`, `model_metadata.json` | 5 tahap: Data Awal → Deduplikasi → Split → `MISelector` (8 fitur) → `ColumnTransformer` (17 kolom). |
| Distribusi Kelas | `dataset_statistics.json` | Membandingkan proporsi sebelum (`100.000`) dan sesudah deduplikasi (`96.146`) beserta penjelasan *class imbalance*. |
| Kamus Data | `descriptive_statistics.csv`, `model_metadata.json` | 8 atribut prediktor + target `diabetes`, membedakan rentang dataset bersih, batas klinis, dan batas teknis input. |
| Distribusi Numerik | `distribution_age.csv`, `distribution_bmi.csv`, `distribution_HbA1c_level.csv`, `distribution_blood_glucose_level.csv` | Masing-masing 20 bin histogram (total `96.146` baris) serta tabel kuartil (`mean`, `std`, `min`, `25%`, `50%`, `75%`, `max`). |
| Distribusi Kategorikal | `categorical_distributions.json` | Lengkap (`96.146` baris): `gender` (`Female` 56.161, `Male` 39.967, `Other` 18), `smoking_history` (6 kategori), `hypertension` (`0`: 88.685, `1`: 7.461), `heart_disease` (`0`: 92.223, `1`: 3.923). |
| Feature vs Target | `feature_vs_target.json` | Statistik numerik (`mean`, `median`, `std`) dan proporsi positif kategorikal untuk `diabetes = 0` (`87.664`) vs `diabetes = 1` (`8.482`). |
| Matriks Korelasi | `correlation_matrix.csv` | Matriks korelasi Pearson 7×7 (fitur numerik/biner + `diabetes`; tidak mencakup variabel kategorikal multi-kelas). |
| Mutual Information | `diabetes_model.pkl` (`MISelector.ranking_`) | Skor univariat dari `MISelector`: `HbA1c_level` (`0,132901`), `blood_glucose_level` (`0,116020`), `age` (`0,043261`), `bmi` (`0,025324`), `hypertension` (`0,014291`), `heart_disease` (`0,009630`), `smoking_history` (`0,008865`), `gender` (`0,000796`). |

## 3. Privasi

Halaman ini hanya menyajikan statistik agregat penelitian dan tidak mengekspos data mentah individu maupun riwayat skrining pengguna.
