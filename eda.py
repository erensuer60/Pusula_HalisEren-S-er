
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

file_path = Path("data/raw/pmr_dataset.xlsx") 
df = pd.read_excel(file_path)

print("İlk 5 satır:\n", df.head())
print("\nVeri şekli:", df.shape)
print("\nSütun bilgileri:")
print(df.info())
print("\nEksik değer sayıları:\n", df.isna().sum())

print("\nSayısal değişkenlerin istatistikleri:\n", df.describe())

categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    print(f"\n{col} sütunu değer sayımları:\n", df[col].value_counts())

numeric_cols = df.select_dtypes(include=['int64','float64']).columns
df[numeric_cols].hist(bins=20, figsize=(15,10))
plt.suptitle("Sayısal Değişken Histogramları")
plt.show()

for col in categorical_cols:
    plt.figure(figsize=(8,4))
    df[col].value_counts().plot(kind='bar')
    plt.title(f"{col} sütunu dağılımı")
    plt.show()

plt.figure(figsize=(10,8))
sns.heatmap(df[numeric_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Sayısal Değişken Korelasyon Matrisi")
plt.show()

plt.figure(figsize=(12,6))
sns.heatmap(df.isna(), cbar=False, cmap="viridis")
plt.title("Eksik Veri Isı Haritası")
plt.show()
