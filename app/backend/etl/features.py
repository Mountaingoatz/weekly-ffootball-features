import os
import pandas as pd
import numpy as np
from app.shared.config import RAW_DIR, FEATURES_PATH

FANTASY_WEIGHTS = {
    "pass_yds": 0.04,   # 1 pt per 25 yds
    "pass_td": 4.0,
    "pass_int": -2.0,
    "rush_yds": 0.1,    # 1 pt per 10 yds
    "rush_td": 6.0,
    "rec_yds": 0.1,
    "rec_td": 6.0,
    "receptions": 0.5,  # half-PPR by default
}

def compute_fantasy_points(row):
    return (
        row.get("passing_yards", 0)*FANTASY_WEIGHTS["pass_yds"] +
        row.get("passing_tds", 0)*FANTASY_WEIGHTS["pass_td"] +
        row.get("interceptions", 0)*FANTASY_WEIGHTS["pass_int"] +
        row.get("rushing_yards", 0)*FANTASY_WEIGHTS["rush_yds"] +
        row.get("rushing_tds", 0)*FANTASY_WEIGHTS["rush_td"] +
        row.get("receiving_yards", 0)*FANTASY_WEIGHTS["rec_yds"] +
        row.get("receiving_tds", 0)*FANTASY_WEIGHTS["rec_td"] +
        row.get("receptions", 0)*FANTASY_WEIGHTS["receptions"]
    )

def load_raw():
    fns = [fn for fn in os.listdir(RAW_DIR) if fn.startswith("weekly_") and fn.endswith(".parquet")]
    if not fns:
        raise SystemExit("No raw weekly parquet found. Run `make ingest` first.")
    # Use the latest file by name
    fns.sort()
    path = os.path.join(RAW_DIR, fns[-1])
    return pd.read_parquet(path)

def build_features():
    df = load_raw()
    # Normalize team column name
    if "team" not in df.columns and "recent_team" in df.columns:
        df = df.rename(columns={"recent_team": "team"})
    # Keep essential columns, if they exist
    keep = ["player_id","player_name","season","week","team","position",
            "passing_yards","passing_tds","interceptions",
            "rushing_yards","rushing_tds","receptions","receiving_yards","receiving_tds",
            "attempts","carries","targets"]
    cols = [c for c in keep if c in df.columns]
    df = df[cols].copy()
    # Standardize types
    for c in ["season","week"]:
        if c in df.columns: df[c] = df[c].astype(int)

    # Fantasy points
    df["fantasy_points"] = df.apply(compute_fantasy_points, axis=1)

    # Offensive usage (attempts + carries + targets) / team total that week
    df["usage_raw"] = df[["attempts","carries","targets"]].fillna(0).sum(axis=1)
    grp = df.groupby(["season","week","team"], dropna=False)["usage_raw"].transform("sum").replace(0, np.nan)
    df["usage_share"] = (df["usage_raw"] / grp).fillna(0.0)

    # Team pass play percentage: attempts / (attempts + carries)
    team_attempts = df.groupby(["season","week","team"], dropna=False)["attempts"].transform("sum").fillna(0)
    team_carries  = df.groupby(["season","week","team"], dropna=False)["carries"].transform("sum").fillna(0)
    denom = (team_attempts + team_carries).replace(0, np.nan)
    df["team_pass_play_pct"] = (team_attempts / denom).fillna(0.0)

    # Lag and rolling features per player (avoid lookahead bias with shift)
    df = df.sort_values(["player_id","season","week"])
    df["lag1_fp"] = df.groupby("player_id")["fantasy_points"].shift(1)
    df["roll3_fp"] = df.groupby("player_id")["fantasy_points"].shift(1).rolling(3).mean().reset_index(level=0, drop=True)

    # Drop rows without enough history for modeling
    feats = df.dropna(subset=["lag1_fp","roll3_fp"]).copy()

    os.makedirs(os.path.dirname(FEATURES_PATH), exist_ok=True)
    feats.to_parquet(FEATURES_PATH, index=False)
    print(f"Features: {len(feats):,} rows -> {FEATURES_PATH}")

if __name__ == "__main__":
    build_features()
