# Panduan skrining dan laporan

Gunakan data sintetis tanpa identitas. Pilih layanan di Beranda. Kesiapan Sistem membedakan artefak tersedia, model dimuat dan API siap. Jika koneksi gagal, periksa kedua server dan pilih Coba Lagi. Tombol tersebut memeriksa layanan tanpa mengulang prediksi.

## Skrining Individu

1. Isi jenis kelamin, usia dalam tahun, hipertensi, penyakit jantung dan riwayat merokok. Pilih kategori sesuai data. Tidak ada jawaban bawaan.
2. Masukkan berat badan dalam kg dan tinggi dalam cm. IMT dihitung dari berat dibagi kuadrat tinggi dalam meter. Atau centang Masukkan IMT langsung untuk mengisi kg/m². Mengganti mode menghapus isian IMT sebelumnya.
3. Isi HbA1c dalam persen dan glukosa darah dalam mg/dL. Periksa satuan. Kolom wajib tidak diisi otomatis. Batas teknis aplikasi berbeda dari rentang dataset referensi. Peringatan rentang tidak menghalangi analisis.
4. Pilih Jalankan Analisis saat semua isian valid dan model siap. Periksa label, skor kelas diabetes, garis ambang, ringkasan input dan batasan. Reset Formulir menghapus isian. Lakukan Skrining Baru menutup hasil.

## Skrining Massal

Unduh template lalu pilih atau tarik satu CSV UTF-8 maksimal 1 MB dengan 1–100 baris data. BOM dan akhir baris Windows didukung. Gunakan koma sebagai pemisah dan titik desimal. Ikuti urutan kolom template. Jangan menambahkan identitas. Gunakan Female, Male atau Other untuk gender. Riwayat merokok menerima No Info, current, ever, former, never dan not current. Gunakan 0 atau 1 untuk hipertensi dan penyakit jantung.

Periksa pratinjau, jumlah data valid dan nomor baris bermasalah. Baris pertama adalah judul. Jika ada kesalahan, perbaiki berkas lalu pilih ulang. Tidak ada pengiriman sebagian. Hapus File mengosongkan pratinjau. Pilih Jalankan Analisis Massal untuk mengirim seluruh baris. Lihat distribusi hasil model dan tabel hasil. Cari nomor baris atau nilai, gunakan filter kelas, geser tabel atau pindah halaman setiap sepuluh baris.

## Sesi dan privasi

Data dan hasil hanya ada dalam memori sesi tab. Anda dapat berpindah halaman dan membuka kembali rincian. Beranda mempertahankan hitungan dan lima aktivitas terbaru selama navigasi. Total Data Dianalisis menghitung baris sukses, termasuk pengulangan. Satu batch sukses menambah satu proses massal. Mengisi, menghitung IMT, memeriksa berkas atau gagal menganalisis tidak menambah statistik. Laporan Dibuat bertambah saat dokumen baru berhasil dibuat. Pratinjau, kegagalan dan unduh ulang tidak mengubah hitungan.

## Riwayat dan laporan

1. Buka Riwayat Skrining. Cari ID anonim, pilih jenis atau hasil individu dan atur urutan waktu. Hasil massal menunjukkan jumlah per kelas. Buka Detail atau pilih aktivitas terbaru di Beranda untuk meninjau hasil asli.
2. Pilih Unduh PDF atau Unduh Excel untuk membuat laporan langsung. Untuk mengatur laporan pilih ikon Buat Laporan atau menu Laporan Skrining. Pilih sumber dan format, lalu tentukan apakah ID permintaan dan waktu pemrosesan disertakan. Identitas model, batasan dan keselamatan selalu tersedia.
3. Periksa pratinjau dan pilih Buat dan Unduh Laporan. Periksa daftar unduhan di peramban. Simpan berkas dengan aman karena memuat data kesehatan. Unduh kembali memakai ID, waktu dan opsi dokumen yang sama.
4. Hapus catatan laporan untuk menghapus referensi unduh ulang saja. Hapus Riwayat menghapus satu hasil dan laporan terkait. Hapus Seluruh Riwayat mengosongkan daftar aktif. Statistik kumulatif Beranda tetap sama. Setiap penghapusan membutuhkan konfirmasi dan tidak dapat dibatalkan setelah dikonfirmasi.

Batas memori adalah 50 riwayat aktif, 100 catatan laporan aktif dan 500 proses skrining per sesi. Hapus catatan saat ruang penuh. Jika batas proses tercapai, pilih Akhiri Sesi. Tindakan ini, memuat ulang halaman atau menutup tab menghapus seluruh hasil dan mengatur ulang statistik. Aplikasi tidak menghapus file yang telah diunduh.

## Batasan

DiaPredict merupakan prototipe akademik sistem pendukung skrining diabetes. Hasil analisis bukan diagnosis medis dan tidak menggantikan pemeriksaan oleh tenaga kesehatan.

Sensitivitas pengujian 68,87%. Model melewatkan 528 dari 1.696 kasus positif. Skor model bukan probabilitas klinis terkalibrasi. Jika terindikasi, konsultasikan hasil dengan tenaga kesehatan. Hasil negatif tidak menyingkirkan kemungkinan diabetes. Pemeriksaan medis tetap diperlukan apabila terdapat gejala atau kekhawatiran kesehatan.

Buka Performa Model untuk melihat evaluasi penelitian. Ikon bulan atau matahari mengubah tema. Gunakan tombol menu pada layar kecil dan Escape untuk menutupnya.

## Penjelasan Hasil Prediksi (SHAP) Phase 05

1. Pada halaman hasil **Skrining Individu** atau **Detail Riwayat**, pilih **Jelaskan Hasil Prediksi** untuk menghitung kontribusi tiap atribut menggunakan `SHAP TreeExplainer`. Penjelasan tidak dijalankan otomatis.
2. Pada **Skrining Massal** atau detail riwayat massal, pilih **Jelaskan** pada baris yang diinginkan (atau **Lihat SHAP** bila sudah tersedia di sesi). Penjelasan hanya menghitung baris tersebut dan tidak mengubah statistik Beranda.
3. Pelajari tiga **Faktor Dominan**, grafik **Kontribusi Fitur** (kiri menurunkan skor, kanan menaikkan skor), grafik **Dari Nilai Dasar ke Keluaran Model** (waterfall), serta tabel **Rincian Kontribusi**.
4. Pada **Laporan Skrining**, centang **Sertakan Penjelasan Model (SHAP)** bila sumber memiliki penjelasan valid. Untuk laporan massal, pilih baris sumber yang ingin disertakan.
5. **Peringatan:** Penjelasan SHAP menggambarkan bagaimana model menggunakan atribut input dalam menghasilkan prediksi. Penjelasan ini tidak membuktikan hubungan sebab-akibat dan tidak menggantikan interpretasi tenaga kesehatan.

## Performa Model & Analisis Dataset Phase 06

- Buka **Performa Model** untuk meninjau enam metrik uji (`Accuracy`, `Precision`, `Recall`, `F1-Score`, `ROC-AUC`, `Average Precision`), Confusion Matrix (mode jumlah atau `%` per kelas aktual), kurva ROC dan Precision-Recall, perbandingan 6 algoritma, *feature importance*, analisis ambang pada validation set, analisis overfitting, dan rincian hiperparameter.
- Buka **Analisis Dataset** untuk melihat ringkasan `100.000` data awal hingga `96.146` data bersih, alur persiapan CRISP-DM, distribusi kelas dan *class imbalance*, kamus data, histogram numerik, matriks korelasi Pearson, pembagian Train/Validation/Test, serta skor Mutual Information (`MISelector`).

## Pemantauan Model & Edukasi Diabetes Phase 07

- Buka **Pemantauan Model** untuk memeriksa status model/API, aktivitas sesi, distribusi skor prediksi sesi, serta pemeriksaan *data drift* terhadap baseline dataset (tersedia setelah ≥ 10 observasi pada sesi aktif).
- Buka **Edukasi Diabetes** untuk membaca 10 topik edukasi kesehatan umum, FAQ, serta tautan referensi resmi WHO dan Kementerian Kesehatan RI.
