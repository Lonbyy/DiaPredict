# DiaPredict Academic v1.0 · Streamlit

Sistem Skrining dan Analisis Diabetes. Prototipe akademik tahap Deployment CRISP-DM. Belum tervalidasi secara klinis. SHAP TreeExplainer tersedia atas permintaan untuk hasil individu atau baris CSV terpilih dan dapat disertakan dalam laporan.

**DiaPredict merupakan prototipe akademik. Hasil skrining bukan diagnosis medis dan tidak menggantikan pemeriksaan oleh tenaga kesehatan.** Gunakan data uji sintetis tanpa identitas. Jangan unggah data pasien. Riwayat Streamlit hanya tersedia selama sesi aktif. Simpan laporan unduhan dengan aman.

## Teknologi dan struktur proyek

Streamlit menjalankan skrining individu dan CSV, penjelasan SHAP atas permintaan, analitik, serta ekspor PDF dan XLSX menggunakan fpdf2 dan openpyxl. Python 3.13 menjalankan model Random Forest Tuned v1.0.0 dengan scikit-learn, pandas dan NumPy. Ambang klasifikasi tetap 0,55.

| Lokasi | Fungsi |
|---|---|
| `streamlit_app.py`, `requirements.txt` | Aplikasi Streamlit dan dependensi Python |
| `.streamlit/config.toml` | Tema dan pembatasan detail kesalahan |
| `backend/app/` | Skema Pydantic, layanan model, SHAP dan pemuat artefak |
| `backend/tests/colab_golden.json` | Enam kasus pembanding independen dari Colab |
| `machine_learning/` | Model privat, metadata dan versi paket ML |
| `data/` | Statistik dataset, evaluasi dan templat CSV |
| `assets/` | Logo, ilustrasi, CSS, ikon dan font lokal |
| `docs/` | Dokumentasi dan manifest SHA-256 `artifacts.csv` |

## Menjalankan Streamlit secara lokal

Gunakan Python **3.13** dari akar proyek. Contoh PowerShell untuk lingkungan virtual baru di Windows berikut dapat dijalankan tanpa mengaktifkan lingkungan secara manual.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Buka [DiaPredict lokal](http://127.0.0.1:8501). Hentikan dengan Ctrl+C. Streamlit memanggil layanan Python secara langsung. Paket FastAPI tetap diperlukan untuk HTTPException di modul layanan. Pada salinan lokal yang sudah memiliki .venv, jalankan perintah terakhir saja. Interpreter lokal berada di .tools/tools. Kedua direktori lokal ini tidak disertakan dalam deployment.

## Rahasia dan akses

Alur skrining lokal tidak memerlukan kunci API. Jika konfigurasi privat dibutuhkan, simpan dalam `.streamlit/secrets.toml` di komputer lokal dan gunakan `st.secrets`. Di Cloud, isi kolom **Secrets** dengan konfigurasi TOML melalui pengaturan aplikasi. Jangan memasukkan nilai asli ke README, kode, log, `.env.example` atau Git. Gunakan hanya placeholder pada berkas contoh. Aturan pengabaian tidak menghapus file yang sudah terlacak. Jika rahasia pernah terekspos, cabut dan ganti kredensial tersebut.

## Deployment ke Streamlit Community Cloud

1. Gunakan repositori GitHub privat yang diizinkan menyimpan model. Pastikan revisi tujuan berisi struktur di atas, termasuk `docs/artifacts.csv` dan `machine_learning/diabetes_model.pkl`. Periksa dengan `git ls-files --error-unmatch machine_learning/diabetes_model.pkl` dan `git cat-file -e HEAD:machine_learning/diabetes_model.pkl` pada revisi tujuan. Verifikasi SHA-256 sesuai manifest sebelum menjalankan aplikasi. Jangan lanjut jika model atau artefak tidak cocok.
2. Setelah memperoleh izin deployment, masuk ke [Community Cloud](https://share.streamlit.io/), buat aplikasi dari GitHub, lalu pilih repositori dan cabang yang sudah diverifikasi. Atur **Main file path** ke `streamlit_app.py`. Biarkan `requirements.txt` di akar proyek.
3. Buka **Advanced settings**, pilih **Python 3.13** dan isi **Secrets** hanya jika diperlukan. Pastikan akses aplikasi dibatasi untuk pengguna yang berwenang. Jika akses privat tidak dapat dipastikan, hentikan proses.
4. Pilih **Deploy** setelah seluruh prasyarat terpenuhi. Periksa status model dan SHAP, lalu uji skrining dan ekspor menggunakan contoh sintetis. Hindari membagikan log yang mengandung informasi sensitif.

Panduan resmi Streamlit mencakup [deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [dependensi](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies) dan [pengelolaan secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

## Penggunaan dan verifikasi

- **Skrining Individu** menerima IMT langsung atau menghitungnya dari tinggi dan berat. **Skrining Massal** menerima CSV UTF-8 sesuai templat, 1–100 baris dan maksimal 1 MB. Seluruh baris harus valid.
- **Riwayat Skrining** memuat hingga 50 proses aktif. Akhiri sesi untuk membersihkan riwayat. **Laporan Skrining** menyediakan PDF dan XLSX. Lampiran SHAP tersedia setelah penjelasan diminta. Kontribusi model tidak menunjukkan sebab-akibat medis.
- **Pemantauan Model** menampilkan PSI mulai 10 observasi aktif. Perubahan distribusi saja tidak membuktikan penurunan akurasi.
- Cocokkan 20 SHA-256 dengan [manifest](docs/artifacts.csv). Gunakan [kasus Colab](backend/tests/colab_golden.json) untuk memeriksa kelas identik dan selisih skor absolut maksimal 1e-12. Jangan membuka model yang asal atau integritasnya tidak terverifikasi.

## Rujukan teknis

Lihat [penjelasan SHAP](docs/EXPLAINABLE_AI.md), [model](docs/MODEL_ANALYTICS.md), [dataset](docs/DATASET_ANALYTICS.md), [pemantauan](docs/MODEL_MONITORING.md) dan [edukasi](docs/DIABETES_EDUCATION.md). Dokumen fase terdahulu juga mencatat implementasi React dan API lama. Gunakan petunjuk Streamlit di README ini untuk menjalankan edisi Academic.
