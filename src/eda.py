from typing import List, Dict, Any
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

NUMERIC_GUESS = {"Yas", "TedaviSuresi", "UygulamaSuresi"}
CATEGORICAL_GUESS = {"Cinsiyet", "KanGrubu", "Uyruk", "Bolum", "TedaviAdi"}
TEXTLIST_GUESS = {"KronikHastalik", "Alerji", "Tanilar", "UygulamaYerleri"}

def basic_overview(df: pd.DataFrame) -> Dict[str, Any]:
    info = {
        "shape": df.shape,
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_perc": (df.isna().mean() * 100).round(2).to_dict(),
        "head": df.head(3).to_dict(orient="records"),
        "tail": df.tail(3).to_dict(orient="records"),
        "describe_numeric": df.select_dtypes(include=np.number).describe().to_dict(),
    }
    return info

def plot_numeric_distributions(df: pd.DataFrame, numeric_cols: List[str]):
    for col in numeric_cols:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce")
        import matplotlib.pyplot as plt
        plt.figure()
        series.hist(bins=30)
        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.tight_layout()

def plot_categorical_counts(df: pd.DataFrame, cat_cols: List[str], top_n: int = 15):
    for col in cat_cols:
        if col not in df.columns:
            continue
        vc = df[col].astype(str).value_counts().head(top_n)
        import matplotlib.pyplot as plt
        plt.figure()
        vc.plot(kind="bar")
        plt.title(f"Top {top_n} categories in {col}")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.tight_layout()

def correlation_heatmap(df: pd.DataFrame, cols: List[str] = None):
    if cols is None:
        cols = df.select_dtypes(include=np.number).columns.tolist()
    if len(cols) < 2:
        return
    corr = df[cols].corr(numeric_only=True)
    import matplotlib.pyplot as plt
    plt.figure()
    plt.imshow(corr, interpolation="nearest")
    plt.colorbar()
    plt.xticks(range(len(cols)), cols, rotation=90)
    plt.yticks(range(len(cols)), cols)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
