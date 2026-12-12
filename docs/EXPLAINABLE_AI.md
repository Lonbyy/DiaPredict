# Explainable AI (SHAP) — DiaPredict v1.0

Dokumen ini menjelaskan arsitektur, kontrak matematis, validasi additivitas, integrasi antarmuka, dan batasan keamanan **Phase 05 — Explainable AI** pada **DiaPredict v1.0**.

## 1. Versi Dependensi dan Kompatibilitas

Penjelasan lokal menggunakan pustaka SHAP yang dipasang tanpa mengubah versi pustaka Machine Learning inti (`scikit-learn==1.6.1`, `pandas==2.2.3`, `numpy==2.4.6`, `cloudpickle==3.1.3` pada `machine_learning/requirements_ml.txt`):

- `shap==0.54.1` (didefinisikan di `backend/requirements_xai.txt` dengan constraint `-c ../machine_learning/requirements_ml.txt`)
- `scipy==1.18.1`
- `slicer==0.0.8`
- `tqdm==4.70.1`
- Beroperasi tanpa `numba` maupun `llvmlite` pada Python 3.13.5.

## 2. Struktur Pipeline dan Pemetaan Fitur

Model asli (`Random Forest Tuned` v1.0.0) terdiri dari 3 langkah pipeline:
1. `selector` (`MISelector`) — mempertahankan 8 atribut input kontrak dalam urutan:
   `HbA1c_level`, `blood_glucose_level`, `age`, `bmi`, `hypertension`, `heart_disease`, `smoking_history`, `gender`.
2. `prep` (`ColumnTransformer`) — mengubah 8 atribut menjadi **17 kolom numerik/one-hot**:
   - Indeks `[0]`: `HbA1c_level` (`StandardScaler`)
   - Indeks `[1]`: `blood_glucose_level` (`StandardScaler`)
   - Indeks `[2]`: `age` (`StandardScaler`)
   - Indeks `[3]`: `bmi` (`StandardScaler`)
   - Indeks `[4, 5]`: `hypertension` (`OneHotEncoder`)
   - Indeks `[6, 7]`: `heart_disease` (`OneHotEncoder`)
   - Indeks `[8..13]`: `smoking_history` (`OneHotEncoder`, 6 kategori)
   - Indeks `[14..16]`: `gender` (`OneHotEncoder`, 3 kategori)
3. `forest` (`RandomForestClassifier`, `n_estimators=100`, `max_depth=15`, `criterion='entropy'`, `classes_=[0, 1]`).

Fungsi `mapping(pipeline)` di `backend/app/services/explain.py` memverifikasi urutan kolom dan mengelompokkan kembali 17 kolom ke 8 atribut asli dengan **penjumlahan bertanda (`math.fsum`)** untuk grup one-hot.

## 3. Ruang Keluaran, Nilai Dasar, dan Validasi Additivitas

- **Metode:** `SHAP TreeExplainer` (`feature_perturbation="tree_path_dependent"`, `model_output="raw"`).
- **Ruang keluaran (`output_space`):** `positive_class_probability` (skor probabilitas kelas positif `1` sebelum ambang `0.55`, rentang `0–1`).
- **Kelas yang dijelaskan (`explained_class`):** `1` (diidentifikasi secara dinamis via `list(forest.classes_).index(1)`).
- **Nilai dasar (`base_value`):** `0.1622705184306356` (`engine.expected_value[index]`).
- **Toleransi additivitas:** `TOLERANCE = 1e-10`.
- **Hasil validasi 6 kasus emas Colab (`backend/tests/colab_golden.json`):**
  - Seluruh 6 kasus memenuhi `|base_value + sum(shap_values) - model_output| <= 2.914335439641036e-16`.
  - Selisih antara `model_output` dan skor prediksi asli `<= 1e-12`.

## 4. Kontrak API

- `GET /api/explain/status`: Mengembalikan `{ explanation_ready, method, initialization_ms, detail }`.
- `POST /api/explain/individual`: Menerima 8 atribut `Input` yang sama dengan `/api/predict/individual`, mengembalikan `model_version`, `method`, `explained_class`, `output_space`, `base_value`, `model_output`, `contributions` (8 item terurut berdasarkan `absolute_value` menurun), `additivity_residual`, `warnings`, dan `processing_ms`.
- Penanganan kegagalan: `422` untuk input tidak valid, `429` jika lock `Explainer` sedang sibuk, `503` jika SHAP belum siap (tanpa menonaktifkan `/api/predict/*`), `500` jika residual/konsistensi gagal.

## 5. Arsitektur Frontend, Sesi, dan Laporan

- **Layanan (`frontend/src/services/explanation.ts`):** Menyediakan `useExplainStatus()` untuk memeriksa kesiapan `/api/explain/status`, `explain(snapshot, line)` untuk permintaan *on-demand* dengan timeout 30 detik, pencegahan permintaan ganda, serta validasi konsistensi terhadap `snapshot.result.results[index].score` (`<= 1e-12`).
- **Komponen (`frontend/src/components/Explanation.tsx`):** Menampilkan ringkasan SHAP, maksimal 3 faktor dominan deterministik, grafik batang horizontal divergen (coral/amber untuk kontribusi positif, teal untuk negatif, dilengkapi tanda `+/-` dan teks arah), grafik waterfall (`Nilai dasar` → kontribusi berurutan → `Keluaran model`), serta tabel rincian kontribusi.
- **Integrasi Sesi (`frontend/src/services/session.ts`):** Penjelasan disimpan terpisah pada `state.explanations[snapshot.id][line]` tanpa memodifikasi snapshot prediksi yang dibekukan (`freeze`). Batas memori mengikuti batas sesi aktif (maksimal 50 riwayat × 100 baris). Penghapusan riwayat (`removeHistory`) dan `endSession()` menghapus penjelasan terkait; respons terlambat untuk snapshot yang telah dihapus diabaikan.
- **Integrasi Dokumen (`pdf.ts` & `excel.ts`):**
  - Pengaturan opsional `Sertakan Penjelasan Model (SHAP)` hanya aktif jika penjelasan valid sudah tersedia.
  - PDF menyertakan ringkasan, faktor dominan, grafik batang vektor, tabel kontribusi, dan cakupan baris.
  - Excel menambahkan worksheet `Penjelasan SHAP` dengan tipe sel numerik penuh tanpa formula atau tautan eksternal.
  - Unduh ulang laporan lama mempertahankan konfigurasi dan snapshot penjelasan saat laporan tersebut dibuat.

## 6. Kinerja, Privasi, dan Batasan Keselamatan

- **Pengukuran kinerja lokal (6 kasus Colab berurutan):** `36,232 ms` hingga `68,997 ms` per permintaan lokal.
- **Privasi:** Tidak ada data kesehatan yang dikirim ke layanan AI eksternal atau disimpan di `localStorage`, `sessionStorage`, `IndexedDB`, URL, atau log server.
- **Peringatan wajib pada seluruh tampilan dan laporan:**
  > *Penjelasan SHAP menggambarkan bagaimana model menggunakan atribut input dalam menghasilkan prediksi. Penjelasan ini tidak membuktikan hubungan sebab-akibat dan tidak menggantikan interpretasi tenaga kesehatan.*

## 7. Catatan Global SHAP (Phase 06)

- Analisis Global SHAP belum dihitung di workspace lokal karena dataset evaluasi mentah (`X_test` / `X_val`) tidak disimpan di workspace. Enam kasus emas Colab dan data skrining pengguna tidak digunakan untuk mewakili Global SHAP. Kebutuhan ekspor agregat dari Google Colab didokumentasikan di `docs/COLAB_EXPORT_REQUIREMENTS.md`.
