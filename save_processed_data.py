# save_processed_data.py
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

df = pd.read_excel("data/raw/pmr_dataset.xlsx")  

df['UygulamaSuresi'] = df['UygulamaSuresi'].astype(str)  
df['UygulamaSuresi'] = df['UygulamaSuresi'].str.extract('(\d+)')  
df['UygulamaSuresi'] = df['UygulamaSuresi'].astype(float)  

num_cols = ['Yas', 'UygulamaSuresi']
num_imputer = SimpleImputer(strategy='median')
df[num_cols] = num_imputer.fit_transform(df[num_cols])

cat_cols = ['Cinsiyet', 'KanGrubu', 'Uyruk', 'Bolum', 'TedaviAdi']
cat_imputer = SimpleImputer(strategy='most_frequent')
df[cat_cols] = cat_imputer.fit_transform(df[cat_cols])

df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

scaler = StandardScaler()
df_encoded[num_cols] = scaler.fit_transform(df_encoded[num_cols])

df_encoded.to_csv("data/processed_pmr_dataset.csv", index=False)
print("İşlenmiş veri kaydedildi: data/processed_pmr_dataset.csv")
