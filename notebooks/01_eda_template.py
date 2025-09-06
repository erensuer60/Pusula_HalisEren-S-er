# 01_eda_template.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from src.eda import basic_overview, plot_numeric_distributions, plot_categorical_counts, correlation_heatmap

DATA_PATH = Path("data/raw/pmr_dataset.csv")  # change if needed
df = pd.read_csv(DATA_PATH)

info = basic_overview(df)
print("Shape:", info["shape"])
print("Dtypes:", info["dtypes"])
print("Missing %:", info["missing_perc"])

numeric_cols = ["Yas", "TedaviSuresi", "UygulamaSuresi"]
plot_numeric_distributions(df, numeric_cols)

categorical_cols = ["Cinsiyet", "KanGrubu", "Uyruk", "Bolum", "TedaviAdi"]
plot_categorical_counts(df, categorical_cols, top_n=15)

correlation_heatmap(df, cols=numeric_cols)

plt.show()
