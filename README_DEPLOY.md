# Dashboard Analisis Kesejahteraan Jawa Timur

## Menjalankan secara lokal
```bash
python -m pip install -r requirements.txt
python -m streamlit run app_v2.py
```

## Deploy ke Streamlit Community Cloud
1. Buat repository baru di GitHub.
2. Upload seluruh isi folder proyek ini ke root repository (bukan folder pembungkus ZIP).
3. Buka https://share.streamlit.io/ dan masuk dengan akun GitHub.
4. Pilih **Create app**, lalu pilih repository dan branch yang berisi proyek.
5. Isi **Main file path** dengan `app_v2.py`.
6. Pilih Python 3.12 bila pilihan versi Python ditampilkan, lalu deploy.

File data `kesejahteraan_jatim_2025.csv` dan peta `peta_jatim.geojson` harus tetap berada satu folder dengan `app_v2.py`.

## Isi proyek
- `app_v2.py`: aplikasi Streamlit utama.
- `kesejahteraan_jatim_2025.csv`: data 38 kabupaten/kota.
- `peta_jatim.geojson`: batas wilayah untuk peta cluster.
- `requirements.txt`: dependensi aplikasi.
- Berkas `.py` dan `.png` lainnya: skrip analisis dan visualisasi pendukung.
