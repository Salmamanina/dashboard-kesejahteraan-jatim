import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv("kesejahteraan_jatim_2025.csv")
kolom = ["persentase_miskin", "tpt", "ipm"]
profil = kolom + ["pengeluaran_per_kapita_ribu"]  # pengeluaran hanya untuk profil
X = StandardScaler().fit_transform(df[kolom])

label = KMeans(n_clusters=3, n_init=50, random_state=42).fit_predict(X)
# Nomor cluster diurutkan dari IPM tertinggi, sama seperti di dashboard
urutan = df.groupby(label)["ipm"].mean().sort_values(ascending=False).index
df["cluster"] = pd.Series(label).map({lama: i + 1 for i, lama in enumerate(urutan)})

print("Rata-rata per cluster:")
print(df.groupby("cluster")[profil].mean().round(2).T)

for c, grup in df.groupby("cluster"):
    print(f"\nCluster {c} ({len(grup)} wilayah):")
    print(", ".join(grup["kabupaten_kota"]))

df.to_csv("hasil_cluster.csv", index=False)
