# Penerapan K-Means Clustering untuk Pengelompokan Kabupaten/Kota di Jawa Timur Berdasarkan Indikator Kesejahteraan Masyarakat

UAS Praktikum Analisa Statistika Terapan
Salma Amanina | 2 Sains Data Terapan B | NRP 3325600038

## Cara membuka dashboard

1. Buka terminal di folder ini.
2. Pasang library (sekali saja):
   pip install streamlit pandas scikit-learn plotly matplotlib
3. Jalankan:
   python -m streamlit run app_v2.py
4. Dashboard terbuka otomatis di browser (http://localhost:8501).

Pengaturan awal dashboard sudah sesuai model utama: k = 3, tiga variabel (persentase penduduk miskin, TPT, IPM).

## Isi folder

| File | Fungsi |
|---|---|
| app_v2.py | Dashboard Streamlit (file yang dijalankan) |
| kesejahteraan_jatim_2025.csv | Dataset: 38 kabupaten/kota, 4 indikator, tahun 2025 |
| peta_jatim.geojson | Batas wilayah untuk peta cluster (GADM 4.0) |
| eda.py | Eksplorasi data (statistik deskriptif); gambar hasilnya: eda_histogram.png, eda_boxplot.png, eda_korelasi.png |
| kmeans.py | Proses K-Means (z-score, k = 3) dan penyimpanan hasil |
| cari_k.py | Evaluasi jumlah cluster k = 2 sampai 7 (elbow, silhouette, Davies-Bouldin) |
| hasil_cluster.csv | Hasil keanggotaan cluster tiap wilayah |
| evaluasi_k.png | Grafik elbow, silhouette, dan Davies-Bouldin untuk k = 2 sampai 7 |

Dashboard membutuhkan kesejahteraan_jatim_2025.csv dan peta_jatim.geojson berada dalam folder yang sama dengan app_v2.py.

## Sumber data

- Persentase penduduk miskin, TPT, IPM: BPS Provinsi Jawa Timur, 2025.
- Pengeluaran per kapita disesuaikan (variabel pendukung): Lampiran 1 publikasi IPM Provinsi Jawa Timur 2025.
- Batas wilayah peta: GADM 4.0.

## Ringkasan model

Model utama memakai tiga variabel (persentase penduduk miskin, TPT, IPM), k = 3, standardisasi z-score, K-Means dengan n_init = 50 dan random_state = 42. Pengeluaran per kapita dipakai untuk profil wilayah, bukan pembentuk cluster. Silhouette 0,383; Davies-Bouldin 0,895. Ukuran cluster 11 (Tinggi), 17 (Menengah), 10 (Prioritas).

## Penggunaan AI

Claude dan ChatGPT dipakai sebagai alat bantu. Rincian prompt, verifikasi, dan refleksi ada pada dokumen Dokumentasi Penggunaan AI.
