import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Cluster Kesejahteraan Jatim", layout="wide")

WARNA = ["#1D4E89", "#0F9D9A", "#E8833A", "#7A5CA8", "#C0504D", "#6B7280"]
px.defaults.color_discrete_sequence = WARNA
px.defaults.template = "plotly_white"

st.markdown(
    """
<style>
.stApp {background:#F5F7FA; color:#1F2937;}
[data-testid="stSidebar"] {background:#FFFFFF; color:#1F2937 !important; border-right:1px solid #E5E7EB;}\n[data-testid="stSidebar"] * {color:#1F2937 !important;}
.hero {background:linear-gradient(120deg,#0B1F3A,#134E6F 70%,#0F7C7A); padding:28px 32px; border-radius:16px; margin-bottom:18px;}
.hero small {color:#8FE3DC; letter-spacing:3px; font-weight:700;}
.hero h1 {color:#FFFFFF; margin:6px 0; font-size:2rem; padding:0;}
.hero p {color:#D7E3EF; margin:0;}
[data-testid="stMetric"] {background:#FFFFFF; border:1px solid #E5E7EB; border-top:4px solid #0F9D9A; border-radius:12px; padding:14px 18px;}
.kartu {background:#FFFFFF; border:1px solid #E5E7EB; border-left:5px solid #0F9D9A; border-radius:12px; padding:14px 18px; margin-bottom:12px; min-height:130px; color:#1F2937;}
.kartu b {color:#0B1F3A;}
</style>
""",
    unsafe_allow_html=True,
)


def kartu(judul, isi, warna="#0F9D9A", wadah=st):
    wadah.markdown(f'<div class="kartu" style="border-left-color:{warna}"><b>{judul}</b><br>{isi}</div>',
                   unsafe_allow_html=True)


@st.cache_data
def muat_peta():
    return json.loads((Path(__file__).parent / "peta_jatim.geojson").read_text(encoding="utf-8"))

NAMA = {
    "persentase_miskin": "Penduduk miskin (%)",
    "tpt": "TPT (%)",
    "ipm": "IPM",
    "pengeluaran_per_kapita_ribu": "Pengeluaran per kapita (ribu Rp/tahun)",
}


UTAMA = ["persentase_miskin", "tpt", "ipm"]


@st.cache_data
def muat_data():
    return pd.read_csv(Path(__file__).parent / "kesejahteraan_jatim_2025.csv")


def klaster(df, fitur, k):
    X = StandardScaler().fit_transform(df[fitur])
    model = KMeans(n_clusters=k, n_init=50, random_state=42).fit(X)
    return X, model


df = muat_data()

st.markdown(
    '<div class="hero"><small>STATISTICAL ANALYTICS &middot; 2025</small>'
    "<h1>Analisis Kesejahteraan Jawa Timur</h1>"
    "<p>Pengelompokan 38 Kabupaten/Kota menggunakan K-Means Clustering &middot; Data BPS Provinsi Jawa Timur</p></div>",
    unsafe_allow_html=True,
)

st.sidebar.header("Pengaturan")
k = st.sidebar.slider("Jumlah cluster (k), utama = 3", 2, 6, 3)
st.sidebar.markdown("**Variabel pembentuk cluster**")
st.sidebar.caption("Utama: miskin, TPT, IPM. Pengeluaran adalah variabel pendukung.")
fitur = [v for v in NAMA if st.sidebar.checkbox(NAMA[v], v in UTAMA, key=v)]
if len(fitur) < 2:
    st.warning("Pilih minimal 2 variabel.")
    st.stop()

X, model = klaster(df, fitur, k)
# Nomor cluster diurutkan dari rata-rata IPM tertinggi supaya konsisten
urutan = df.groupby(model.labels_)["ipm"].mean().sort_values(ascending=False).index
peta = {lama: baru + 1 for baru, lama in enumerate(urutan)}
nomor = pd.Series(model.labels_).map(peta)

default = k == 3 and fitur == UTAMA
label3 = {1: "1 - Kesejahteraan tinggi", 2: "2 - Kesejahteraan menengah", 3: "3 - Perlu prioritas"}
hasil = df.copy()
hasil["cluster"] = nomor.map(label3) if default else "Cluster " + nomor.astype(str)
urut_label = sorted(hasil["cluster"].unique())

st.sidebar.markdown("**Tampilkan cluster**")
pilih = [c for c in urut_label if st.sidebar.checkbox(c, True, key=f"c_{c}")]
warna_cluster = dict(zip(urut_label, WARNA))
tampil = hasil[hasil["cluster"].isin(pilih)]

if not default:
    st.info("Mode eksplorasi: pengaturan berbeda dari hasil utama (k=3: miskin, TPT, IPM).")

for kol, (judul, nilai) in zip(st.columns(4), [
    ("Kabupaten/Kota", len(df)), ("Indikator dipakai", len(fitur)), ("Jumlah cluster", k),
    ("Silhouette", f"{silhouette_score(X, model.labels_):.3f}")]):
    kol.metric(judul, nilai)

tab = st.tabs(["Data", "EDA", "Tahapan", "Hasil Cluster", "Evaluasi", "Critical Thinking", "Kesimpulan"])

with tab[0]:
    a, b, c = st.columns(3)
    kartu("Unit analisis", "38 wilayah: 29 kabupaten dan 9 kota di Jawa Timur.", wadah=a)
    kartu("Kualitas data", f"Data kosong: {int(df.isna().sum().sum())}. Duplikat: {int(df.duplicated().sum())}.", wadah=b)
    kartu("Periode", "Seluruh indikator memakai tahun 2025.", wadah=c)
    st.dataframe(df.rename(columns=NAMA), hide_index=True, width="stretch")
    st.markdown(
        "**Sumber:** BPS Provinsi Jawa Timur (jatim.bps.go.id). Persentase penduduk miskin, TPT, "
        "dan IPM dari tabel statistik 2025. Pengeluaran per kapita disesuaikan dari Lampiran 1 "
        "publikasi *Indeks Pembangunan Manusia Provinsi Jawa Timur 2025*. "
        "Batas wilayah peta: GADM 4.0."
    )

with tab[1]:
    st.subheader("Statistik deskriptif")
    st.dataframe(df[list(NAMA)].describe().T.rename(index=NAMA).round(2), width="stretch")
    st.caption("Skala tiap variabel sangat berbeda, sehingga variabel clustering perlu distandardisasi.")
    v = st.selectbox("Pilih variabel", list(NAMA), format_func=NAMA.get)
    q1, q2, q3 = df[v].quantile([0.25, 0.5, 0.75])
    batas_bawah, batas_atas = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    pencilan = df.loc[(df[v] < batas_bawah) | (df[v] > batas_atas), "kabupaten_kota"].tolist()
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(df, x=v, nbins=10, labels=NAMA, title="Distribusi"))
    arah = "lebih besar" if df[v].mean() > q2 else "lebih kecil"
    a.caption(f"Rata-rata {df[v].mean():,.2f} {arah} dari median {q2:,.2f}. Rentang {df[v].min():,.2f} sampai {df[v].max():,.2f}.")
    b.plotly_chart(px.box(df, y=v, points="all", hover_name="kabupaten_kota", labels=NAMA, title="Boxplot"))
    b.caption(f"Outlier (metode IQR): {', '.join(pencilan) or 'tidak ada'}. "
              f"Separuh wilayah berada di antara {q1:,.2f} dan {q3:,.2f}.")
    urut_v = df.sort_values(v)
    batang = px.bar(urut_v, x=v, y="kabupaten_kota", orientation="h", labels=NAMA | {"kabupaten_kota": ""},
                    title="Perbandingan antarwilayah", text=v)
    batang.update_layout(height=950)
    batang.update_yaxes(dtick=1)
    st.plotly_chart(batang)
    st.caption(f"Tertinggi: {urut_v.iloc[-1]['kabupaten_kota']}. Terendah: {urut_v.iloc[0]['kabupaten_kota']}. "
               "Tinggi tidak selalu berarti baik: untuk kemiskinan dan TPT, makin rendah makin baik.")
    kor = df[list(NAMA)].corr()
    st.plotly_chart(
        px.imshow(kor.rename(index=NAMA, columns=NAMA), text_auto=".2f",
                  zmin=-1, zmax=1, color_continuous_scale="RdBu_r", title="Korelasi")
    )
    st.markdown(f"""
- **IPM dan pengeluaran ({kor.loc['ipm', 'pengeluaran_per_kapita_ribu']:.2f}):** sangat searah, wajar karena pengeluaran adalah komponen IPM.
- **IPM dan kemiskinan ({kor.loc['ipm', 'persentase_miskin']:.2f}):** wilayah dengan IPM tinggi cenderung kemiskinannya rendah.
- **TPT dan kemiskinan ({kor.loc['tpt', 'persentase_miskin']:.2f}):** wilayah yang lebih miskin cenderung TPT-nya lebih rendah.
- Korelasi menunjukkan hubungan, bukan sebab-akibat.
""")

with tab[2]:
    langkah = [
        ("1. Pengumpulan data", "Empat indikator BPS untuk tahun 2025."),
        ("2. Preprocessing", "Samakan nama wilayah, buang baris provinsi, gabungkan, cek data kosong dan duplikat."),
        ("3. EDA", "Deskriptif, distribusi, outlier (dipertahankan), korelasi."),
        ("4. Standardisasi", "Z-score pada miskin, TPT, IPM karena skala berbeda."),
        ("5. K-Means", "n_init=50, random_state=42."),
        ("6. Evaluasi", "Elbow, silhouette, Davies-Bouldin."),
        ("7. Interpretasi", "Profil cluster, kesimpulan, rekomendasi."),
    ]
    for awal in (0, 4):
        for kol, (j, isi) in zip(st.columns(4), langkah[awal:awal + 4]):
            kartu(j + (" &rarr;" if j[0] != "7" else ""), isi, wadah=kol)
    kartu("Alasan memilih K-Means",
          "Semua variabel numerik, jumlah data kecil, dan pusat cluster mudah dijelaskan sebagai profil wilayah.")

with tab[3]:
    if tampil.empty:
        st.info("Pilih minimal satu cluster di sidebar.")
    else:
        if default:
            ket = {
                label3[1]: "Kemiskinan terendah dan IPM tertinggi, tetapi TPT tertinggi.",
                label3[2]: "Kemiskinan, TPT, dan IPM berada di tengah.",
                label3[3]: "Kemiskinan tertinggi dan IPM terendah, dengan TPT terendah.",
            }
            for kol, nama in zip(st.columns(3), urut_label):
                g = hasil[hasil["cluster"] == nama]
                r = g[list(NAMA)].mean()
                kartu(f"Cluster {nama} ({len(g)} wilayah)",
                      f"{ket[nama]}<br><br>Miskin {r['persentase_miskin']:.2f}% &middot; TPT {r['tpt']:.2f}% &middot; "
                      f"IPM {r['ipm']:.2f}<br><small>Pendukung: pengeluaran {r['pengeluaran_per_kapita_ribu']:,.0f} ribu</small>",
                      warna_cluster[nama], kol)
        st.subheader("Peta persebaran cluster")
        peta = px.choropleth_map(
            tampil, geojson=muat_peta(), locations="kabupaten_kota", featureidkey="properties.kabupaten_kota",
            color="cluster", hover_name="kabupaten_kota", hover_data={v: True for v in NAMA} | {"kabupaten_kota": False},
            labels=NAMA, category_orders={"cluster": urut_label}, color_discrete_map=warna_cluster,
            map_style="white-bg", center={"lat": -7.6, "lon": 113.6}, zoom=6.8, opacity=0.95)
        peta.update_traces(marker_line_color="white", marker_line_width=1)
        peta.update_layout(height=620, margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h"))
        st.plotly_chart(peta)
        x = st.selectbox("Sumbu X", list(NAMA), index=0, format_func=NAMA.get)
        y = st.selectbox("Sumbu Y", list(NAMA), index=2, format_func=NAMA.get)
        st.plotly_chart(
            px.scatter(tampil, x=x, y=y, color="cluster", hover_name="kabupaten_kota", labels=NAMA,
                       category_orders={"cluster": urut_label}, color_discrete_map=warna_cluster)
        )
        st.subheader("Profil rata-rata per cluster")
        profil = tampil.groupby("cluster")[list(NAMA)].mean().round(2)
        profil.insert(0, "Jumlah wilayah", tampil.groupby("cluster").size())
        st.dataframe(profil.rename(columns=NAMA), width="stretch")
        st.subheader("Anggota cluster")
        st.dataframe(tampil.sort_values(["cluster", "kabupaten_kota"]).rename(columns=NAMA),
                     hide_index=True, width="stretch")
        st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False), "hasil_cluster.csv")

with tab[4]:
    a, b = st.columns(2)
    a.metric("Silhouette (makin tinggi makin baik)", f"{silhouette_score(X, model.labels_):.3f}")
    b.metric("Davies-Bouldin (makin rendah makin baik)", f"{davies_bouldin_score(X, model.labels_):.3f}")
    baris = []
    for i in range(2, 8):
        Xi, m = klaster(df, fitur, i)
        baris.append({"k": i, "Inertia": m.inertia_, "Silhouette": silhouette_score(Xi, m.labels_),
                      "Davies-Bouldin": davies_bouldin_score(Xi, m.labels_)})
    ev = pd.DataFrame(baris)
    for nama, judul in [("Inertia", "Elbow (inertia)"), ("Silhouette", "Silhouette"), ("Davies-Bouldin", "Davies-Bouldin")]:
        grafik = px.line(ev, x="k", y=nama, markers=True, title=judul)
        grafik.add_vline(x=3, line_dash="dash", line_color="#E8833A")
        st.plotly_chart(grafik)
    st.markdown(
        """
**Hasil utama (miskin, TPT, IPM):** k=3 dengan silhouette **0,383** dan Davies-Bouldin **0,895**, sedikit lebih baik dari k=2.

**Catatan jujur:** k=4 memberi metrik lebih baik (silhouette 0,394; Davies-Bouldin 0,683), tetapi salah satu cluster hanya
berisi satu wilayah. k=3 dipilih karena kelompoknya lebih berguna untuk interpretasi.

Grafik di atas mengikuti variabel yang sedang dipilih di sidebar.
"""
    )

with tab[5]:
    isi = [
        ("Redundansi variabel", "Pengeluaran adalah komponen IPM (korelasi 0,93), sehingga hanya dipakai sebagai variabel pendukung."),
        ("TPT rendah belum tentu sejahtera", "TPT berkorelasi negatif dengan kemiskinan. Dugaan belum diuji: banyak warga bekerja meski berpenghasilan rendah."),
        ("Korelasi bukan sebab-akibat", "Clustering hanya mengelompokkan kemiripan."),
        ("Batas cluster tidak tegas", "Silhouette rendah hingga sedang; wilayah perbatasan bisa berpindah."),
        ("Keterbatasan data", "Satu tahun, tiga indikator pembentuk cluster, rata-rata wilayah menutupi ketimpangan di dalamnya."),
        ("Pengembangan", "Tambah indikator, analisis multi-tahun, bandingkan dengan metode hierarki."),
    ]
    for i in range(0, 6, 2):
        for kol, (j, t) in zip(st.columns(2), isi[i:i + 2]):
            kartu(j, t, "#E8833A", kol)

    st.subheader("Perbandingan variabel (k=3)")

    def selaras(label):
        urut = df.groupby(label)["ipm"].mean().sort_values(ascending=False).index
        return pd.Series(label).map({lama: i + 1 for i, lama in enumerate(urut)})

    _, acuan_model = klaster(df, UTAMA, 3)
    acuan = selaras(acuan_model.labels_)
    uji = []
    for nama, var in [("Utama: miskin, TPT, IPM", UTAMA), ("Ditambah pengeluaran (4 variabel)", list(NAMA))]:
        Xu, mu = klaster(df, var, 3)
        pindah = df.loc[acuan != selaras(mu.labels_), "kabupaten_kota"].tolist()
        uji.append({"Model": nama, "Silhouette": round(silhouette_score(Xu, mu.labels_), 3),
                    "Davies-Bouldin": round(davies_bouldin_score(Xu, mu.labels_), 3),
                    "Adjusted Rand Index": round(adjusted_rand_score(acuan_model.labels_, mu.labels_), 3),
                    "Jumlah pindah": len(pindah)})
    st.dataframe(pd.DataFrame(uji), hide_index=True, width="stretch")
    st.caption("Anggota cluster sama persis (ARI = 1), sedangkan metrik tiga variabel lebih baik.")

with tab[6]:
    st.subheader("Ringkasan hasil utama (k=3: miskin, TPT, IPM)")
    _, utama = klaster(df, UTAMA, 3)
    urut = df.groupby(utama.labels_)["ipm"].mean().sort_values(ascending=False).index
    ciri = [
        ("Kesejahteraan tinggi", "Kemiskinan terendah dan IPM tertinggi, tetapi TPT tertinggi.",
         "Perluasan lapangan kerja dan pelatihan sesuai kebutuhan industri."),
        ("Kesejahteraan menengah", "Kemiskinan, TPT, dan IPM berada di tengah.",
         "Peningkatan pendidikan dan produktivitas usaha lokal."),
        ("Perlu prioritas", "Kemiskinan tertinggi dan IPM terendah, dengan TPT terendah.",
         "Pengentasan kemiskinan, akses pendidikan dan kesehatan, kualitas pekerjaan."),
    ]
    for kol, lama, (j, c, r), w in zip(st.columns(3), urut, ciri, WARNA):
        g = df[utama.labels_ == lama]
        rata = g[list(NAMA)].mean()
        kartu(f"{j} ({len(g)} wilayah)",
              f"{c}<br><br>Miskin {rata.iloc[0]:.2f}% &middot; TPT {rata.iloc[1]:.2f}% &middot; IPM {rata.iloc[2]:.2f} "
              f"&middot; Pengeluaran {rata.iloc[3]:,.0f} ribu<br><br><b>Rekomendasi (usulan awal):</b> {r}"
              f"<br><br><small>{', '.join(g['kabupaten_kota'])}</small>", w, kol)
    kartu("Temuan utama",
          "Wilayah Jawa Timur terbagi dalam tiga profil kesejahteraan. TPT tidak searah dengan indikator lain, "
          "sehingga kesejahteraan tidak cukup dinilai dari pengangguran saja.")
    st.caption("Label cluster bersifat relatif di antara kabupaten/kota Jawa Timur, bukan standar resmi.")
