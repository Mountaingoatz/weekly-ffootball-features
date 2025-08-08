import argparse, os
import pandas as pd
import nfl_data_py as nfl
from app.shared.config import RAW_DIR

def ingest(seasons):
    seasons = [int(s) for s in seasons]
    print(f"Downloading weekly data for seasons: {seasons}")
    df = nfl.import_weekly_data(seasons)
    # Normalize column names
    df.columns = [c.lower() for c in df.columns]
    path = os.path.join(RAW_DIR, f"weekly_{min(seasons)}_{max(seasons)}.parquet")
    os.makedirs(RAW_DIR, exist_ok=True)
    df.to_parquet(path, index=False)
    print(f"Wrote {len(df):,} rows -> {path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", nargs="+", required=True)
    args = ap.parse_args()
    ingest(args.seasons)
