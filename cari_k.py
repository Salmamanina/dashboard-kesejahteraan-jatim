import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score

df = pd.read_csv("kesejahteraan_jatim_2025.csv")
kolom = ["persentase_miskin", "tpt", "ipm"]  # pengeluaran = variabel pendukung
X = StandardScaler().fit_transform(df[kolom])

hasil = []
for k in range(2, 8):
    model = KMeans(n_clusters=k, n_init=50, random_state=42)
    label = model.fit_predict(X)
    hasil.append({
        "k": k,
        "inertia": model.inertia_,
        "silhouette": silhouette_score(X, label),
        "davies_bouldin": davies_bouldin_score(X, label),
        "anggota": sorted(pd.Series(label).value_counts().tolist(), reverse=True),
    })

hasil = pd.DataFrame(hasil)
print(hasil.round(3).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, m in zip(axes, ["inertia", "silhouette", "davies_bouldin"]):
    ax.plot(hasil["k"], hasil[m], marker="o")
    ax.set_title(m)
    ax.set_xlabel("k")
plt.tight_layout()
plt.savefig("evaluasi_k.png", dpi=150)