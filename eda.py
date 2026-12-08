import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("kesejahteraan_jatim_2025.csv")
kolom = ["persentase_miskin", "tpt", "ipm", "pengeluaran_per_kapita_ribu"]

# 1. Kualitas data
print("Ukuran data:", df.shape)
print("\nData kosong:\n", df.isna().sum())
print("\nData duplikat:", df.duplicated().sum())

# 2. Statistik deskriptif
print("\nStatistik deskriptif:\n", df[kolom].describe().round(2).T)

# 3. Histogram
df[kolom].hist(bins=10, figsize=(10, 7), edgecolor="black")
plt.suptitle("Distribusi Indikator Kesejahteraan 2025")
plt.tight_layout()
plt.savefig("eda_histogram.png", dpi=150)
plt.close()

# 4. Boxplot untuk cek outlier
fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, k in zip(axes, kolom):
    sns.boxplot(y=df[k], ax=ax)
    ax.set_title(k, fontsize=9)
plt.tight_layout()
plt.savefig("eda_boxplot.png", dpi=150)
plt.close()

# 5. Korelasi
plt.figure(figsize=(7, 5))
sns.heatmap(df[kolom].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.tight_layout()
plt.savefig("eda_korelasi.png", dpi=150)
plt.close()

# 6. Daftar outlier (metode IQR)
print("\nOutlier:")
for k in kolom:
    q1, q3 = df[k].quantile([0.25, 0.75])
    iqr = q3 - q1
    out = df[(df[k] < q1 - 1.5 * iqr) | (df[k] > q3 + 1.5 * iqr)]
    print(k, "->", out["kabupaten_kota"].tolist())