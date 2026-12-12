# Analitik Performa Model — DiaPredict v1.0

Dokumen ini menjelaskan sumber data, metode visualisasi, validasi numerik, dan batasan halaman **Performa Model** (`Phase 06`).

## 1. Identitas Model

- **Model:** Random Forest Tuned (`model_metadata.json` -> `RF tuned`)
- **Versi:** `1.0.0`
- **Ambang klasifikasi produksi:** `0.55` (dikunci di metadata, tidak dapat diubah dari antarmuka analitik)
- **Sumber evaluasi akhir:** `data/evaluation/evaluation_metrics.json` dan `data/evaluation/confusion_matrix.json` pada data pengujian (`19.230` observasi).

## 2. Sumber Data & Visualisasi

| Bagian | Sumber Artefak | Split / Observasi | Keterangan |
| --- | --- | --- | --- |
| Enam Kartu Metrik | `evaluation_metrics.json` | Test (`19.230`) | Accuracy `97,14%`, Precision `98,15%`, Recall `68,87%`, F1-Score `80,94%`, ROC-AUC `97,39%`, Average Precision `87,59%`. |
| Baseline vs Tuned | `model_comparison.csv` & `evaluation_metrics.json` | Test (`19.230`) | Membandingkan Baseline (`threshold 0,5`) vs Final (`threshold 0,55`) beserta selisih poin persentase. |
| Confusion Matrix | `confusion_matrix.json` | Test (`19.230`) | `TN=17.512`, `FP=22`, `FN=528`, `TP=1.168`. Mendukung mode jumlah observasi dan `%` per kelas aktual. |
| Kurva ROC | `roc_curve.csv` | Test (`19.230`) | `2.764` titik `(fpr, tpr)` asli disampling deterministik menjadi `232` titik untuk rendering browser dengan garis acak referensi. |
| Kurva Precision-Recall | `pr_curve.csv` | Test (`19.230`) | `15.239` titik `(recall, precision)` asli disampling deterministik menjadi `222` titik. Menampilkan Average Precision (`87,59%`) yang berbeda dari integral trapezoidal. |
| Perbandingan Algoritma | `algorithm_comparison.csv` | Validation (`15.384`) | 6 algoritma: Random Forest, Random Forest (Balanced), Logistic Regression, Decision Tree (Balanced), Decision Tree, Logistic Regression (Balanced). |
| Feature Importance | `feature_importance.csv` | Evaluation | Nilai `importance` dan `std` untuk 8 atribut asli (berbeda dari Mutual Information maupun SHAP lokal). |
| Threshold Analysis | `threshold_analysis.csv` | Validation (`15.384`) | Filter untuk `RF tuned`, `RF seleksi dan bobot`, dan `Baseline terbaik: Random Forest` dengan garis penanda ambang `0,55`. |
| Overfitting Analysis | `overfitting_analysis.csv` | Train / Val / Test | Membandingkan Train (`61.532`), Validation (`15.384`), dan Test (`19.230`). Gap F1 Train–Validation = `0,0146` (`1,46` poin %). |
| Hyperparameter | `model_metadata.json` | — | Ditampilkan dalam bagian `<details>` yang dapat diperluas. |
| Global SHAP | `global_shap_summary.json` | Test (`1.000` sampel) | `TreeExplainer` (`tree_path_dependent`, `output_space="raw"`, `random_state=42`, `stratified X_test`). Agregasi *signed one-hot sum* ke 8 atribut asli lalu `mean(|SHAP|)`. |

## 3. Batasan dan Keselamatan

- Prototipe akademik; belum tervalidasi secara klinis.
- Sensitivitas pengujian `68,87%`: `528` dari `1.696` kasus positif terlewat. Hasil negatif tidak menyingkirkan kemungkinan diabetes, dan skor model bukan probabilitas klinis terkalibrasi.
