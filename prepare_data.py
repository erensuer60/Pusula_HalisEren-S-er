import argparse
import pandas as pd
from pathlib import Path
from src.preprocess import fit_transform_and_export

def main():
    parser = argparse.ArgumentParser(description="Preprocess PMR dataset to model-ready format.")
    parser.add_argument("--input", required=True, help="Path to input CSV/XLSX file.")
    parser.add_argument("--output", required=True, help="Path to output file (.parquet or .csv).")
    parser.add_argument("--save-pipeline", default="data/processed/preprocess_pipeline.joblib", help="Path to save the fitted pipeline.")
    args = parser.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    if in_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(in_path)
    else:
        df = pd.read_csv(in_path)

    df.columns = [c.strip() for c in df.columns]

    out = fit_transform_and_export(df, args.output, pipeline_path=args.save_pipeline)

    print(f"Processed shape: {out.shape}")
    print(f"Saved to: {args.output}")
    print(f"Pipeline saved to: {args.save_pipeline}")

if __name__ == "__main__":
    main()
