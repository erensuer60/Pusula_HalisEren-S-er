# EDA Report (Template)

> Replace placeholders with your actual findings after running EDA.

## 1. Dataset Snapshot
- Rows: _2235 (expected)_
- Columns: _13 (expected)_
- Target: `TedaviSuresi`

## 2. Data Quality
- Missing values summary
- Type issues and fixes
- Duplicates / anomalies

## 3. Distributions
- Numeric: `Yas`, `UygulamaSuresi`, `TedaviSuresi` (target)
- Categorical: `Cinsiyet`, `KanGrubu`, `Uyruk`, `Bolum`, `TedaviAdi`
- List-like: `KronikHastalik`, `Alerji`, `Tanilar`, `UygulamaYerleri` (counts and top tokens)

## 4. Key Patterns
- Correlations and relationships (esp. with `TedaviSuresi`)
- Notable group differences (e.g., by `Bolum` or `TedaviAdi`)

## 5. Preprocessing Decisions
- Imputation strategies
- Normalization & encoding plan
- Feature engineering for list-like columns
- Outlier handling (if any)

## 6. Outputs
- `data/processed/train_ready.parquet`
- `data/processed/preprocess_pipeline.joblib`
