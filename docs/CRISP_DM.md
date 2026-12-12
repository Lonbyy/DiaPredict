# Deployment dan evaluasi

Lima tahap Colab mencakup pemahaman bisnis, pemahaman data, persiapan, pemodelan dan evaluasi. Tahap keenam menyajikan artefak lokal melalui FastAPI dan React. Phase 02 menambahkan inferensi lokal melalui FastAPI.

Data awal 100.000, duplikat 3.854, data bersih 96.146. Pembagian 61.532 pelatihan, 15.384 validasi dan 19.230 pengujian. Model RF tuned v1.0.0 memakai delapan masukan sesuai template, 100 pohon, kedalaman maksimum 15, entropy, sqrt, bootstrap, minimum daun 8, minimum pemisahan 2, bobot kelas 1 dan 2, random_state 42 dan ambang 0,55.

evaluation_metrics.json dan model_comparison.csv memakai rasio 0–1. Kalikan 100 untuk persen. Baris Final sama dengan Test di overfitting_analysis.csv. Baris RF tuned pada 0,55 di threshold_analysis.csv cocok dengan Validation. Gap F1 pelatihan dikurangi validasi 0,0146. Model awal internal pada 0,5 berasal dari model_comparison.csv. Jangan menggantinya dengan baris Random Forest dari algorithm_comparison.csv.

TN 17.512, FP 22, FN 528 dan TP 1.168 menghasilkan akurasi 97,14%, presisi 98,15%, sensitivitas 68,87% dan F1 80,94%. ROC-AUC 97,39% dan Average Precision 87,59% dicocokkan antarartefak karena keduanya tidak dapat diturunkan dari satu matriks. Sensitivitas awal 69,34%. Selisih dihitung sebelum pembulatan.

Phase 02 selesai. Referensi Google Colab menggunakan Python 3.13.18 dan runtime lokal menggunakan Python 3.13.5. Keduanya memakai scikit-learn 1.6.1. Deserialisasi berhasil di proses lokal terpisah.

Uji test_colab_golden memeriksa SHA-256 model, versi 1.0.0 dan ambang 0,55 terhadap backend/tests/colab_golden.json. Seluruh enam kasus sintetis menghasilkan kelas identik dan selisih skor absolut maksimal 1e-12 sesuai kriteria untuk API individu dan massal. Pada pemeriksaan ulang batch, selisih maksimum teramati 0. Hasil ini berlaku untuk enam kasus tersebut dan tidak membuktikan validitas klinis.

## Deployment Phase 03

Formulir individu dan CSV memakai pipeline yang sama melalui FastAPI. Uji antarmuka membandingkan enam masukan sintetis Colab dengan hasil POST individu dan batch pada toleransi absolut 1e-12 dengan kelas identik. Grafik batch hanya merangkum kelas keluaran per berkas. Evaluasi penelitian menggunakan data pengujian berlabel tetap berada di Performa Model. Tidak ada pelatihan, perubahan preprocessing atau perubahan ambang.

## Pipeline aktual

MISelector mempertahankan delapan fitur dan mengurutkannya sesuai selected_features. Pipeline terluar tidak menyediakan feature_names_in_. DataFrame awal mengikuti input_features. Nama fitur setelah seleksi cocok dengan feature_names_in_ pada ColumnTransformer. StandardScaler menangani HbA1c_level, blood_glucose_level, age, bmi. OneHotEncoder menangani hypertension, heart_disease, smoking_history, gender. Kategori asing ditolak sebelum transformasi walaupun encoder mengabaikannya.

RandomForestClassifier menghasilkan skor melalui predict_proba. Kolom positif dicari melalui classes_. Ambang metadata 0,55 diterapkan dengan >= tanpa pembulatan. Joblib berjalan berurutan saat inferensi untuk menjaga urutan penjumlahan pohon tanpa mengubah parameter estimator. Tidak ada pelatihan atau kalibrasi ulang. Pengujian lokal menggunakan input sintetis dan perbandingan langsung pipeline dengan API. Skor bukan probabilitas klinis terkalibrasi.

## Deployment Phase 04

Respons inferensi sukses dan delapan atributnya disalin ke riwayat memori yang dibekukan secara rekursif. ID permintaan mencegah pencatatan ganda. Setiap salinan mempertahankan urutan serta nomor baris, distribusi batch, kelas, skor, label, peringatan, versi model, ambang, waktu proses dan waktu skrining. Detail dan dokumen membaca salinan ini tanpa mengubah keputusan model atau memanggil inferensi. Tidak ada perubahan pada pipeline, seleksi fitur, estimator atau ambang.

PDF dan XLSX memuat batasan dari respons asli serta disclaimer akademik. Ringkasan batch menghitung kelas prediksi dalam berkas tersebut. Tidak ada pengukuran prevalensi atau performa baru. Beranda menghitung keberhasilan sepanjang sesi. Riwayat menghitung catatan yang belum dihapus. Pembaruan ini tidak mengubah validitas klinis model.

## Deployment Phase 05 — Explainable AI

Phase 05 menambahkan penjelasan lokal `SHAP TreeExplainer` (`tree_path_dependent`, `model_output="raw"`) atas `RandomForestClassifier` terlatih tanpa pelatihan ulang, tanpa perubahan `MISelector`, preprocessing, atau ambang `0,55`. Tujuh belas kolom hasil transformasi (`17` kolom) diagregasikan kembali ke `8` atribut asli dengan penjumlahan bertanda dalam ruang `positive_class_probability`. Enam kasus emas Colab menghasilkan residual additivitas maksimal `2,91e-16` (`<= 1e-10`). Penjelasan hanya menggambarkan penggunaan atribut oleh model dan tidak membuktikan kausalitas klinis.

## Deployment Phase 06 — Analitik Model & Dataset

Phase 06 menyajikan seluruh artefak Data Understanding, Data Preparation, Modeling, dan Evaluation dari Google Colab secara transparan pada halaman Performa Model dan Analisis Dataset tanpa pelatihan ulang maupun data buatan. Lihat `docs/MODEL_ANALYTICS.md`, `docs/DATASET_ANALYTICS.md`, dan `docs/COLAB_EXPORT_REQUIREMENTS.md`.
