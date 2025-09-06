# Pusula_HalisEren-Suer — Data Science Intern Case

**Name:** _Halis Eren_  
**Surname:** _Süer_  
**Email:** _erensuer60@gmail.com_

This repository contains my solution for the **Pusula Data Science Intern Case**.  
Goal: Perform in-depth EDA and make the dataset **model-ready** for the target variable **`TedaviSuresi`**.

## How to run

1. Make sure Python 3 is installed and required packages are available:
   ```bash
   pip install pandas scikit-learn
Place the raw dataset under data/raw/:

Example path: data/raw/pmr_dataset.xlsx

Run the preprocessing script to create the model-ready dataset:

bash
Kodu kopyala
python save_processed_data.py
The processed, model-ready dataset will be saved as:

data/processed_pmr_dataset.csv

Optionally, review the EDA and findings in the Word report:

reports/pmr_eda_report.docx

Repository Structure
bash
Kodu kopyala
Pusula_HalisEren-Suer/
├── data/
│   ├── raw/                 # Original dataset (Excel)
│   └── processed/           # Processed dataset output
├── reports/
│   └── pmr_eda_report.docx  # EDA findings
├── save_processed_data.py    # Script to preprocess and save CSV
├── README.md
Notes
Target variable: TedaviSuresi

Columns expected in the dataset:

HastaNo, Yas, Cinsiyet, KanGrubu, Uyruk, KronikHastalik, Bolum, Alerji, Tanilar, TedaviAdi, TedaviSuresi, UygulamaYerleri, UygulamaSuresi