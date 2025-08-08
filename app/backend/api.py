from fastapi import FastAPI, Query
from typing import Optional, List
import os, joblib, pandas as pd
from app.shared.config import FEATURES_PATH, MODEL_PATH

app = FastAPI(title="NFL 90s Grit API")

def _load_features():
    if not os.path.exists(FEATURES_PATH):
        raise RuntimeError("Features not found. Run `make features`.")
    return pd.read_parquet(FEATURES_PATH)

def _load_model():
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError("Model not found. Run `make train`.")
    blob = joblib.load(MODEL_PATH)
    return blob["model"], blob["feature_cols"]

@app.get("/health")
def health():
    return {"ok": True}

@app.get("/players")
def players(position: Optional[str] = None, team: Optional[str] = None):
    df = _load_features()
    if position: df = df[df["position"] == position]
    if team: df = df[df["team"] == team]
    out = df[["player_id","player_name","position","team"]].drop_duplicates().sort_values("player_name").to_dict(orient="records")
    return {"players": out}

@app.get("/features")
def features(season: Optional[int] = None, week: Optional[int] = None,
            position: Optional[str] = None, team: Optional[str] = None,
            player_ids: Optional[str] = Query(None, description="Comma-separated player_ids")):
    df = _load_features()
    if season is not None: df = df[df["season"] == season]
    if week is not None: df = df[df["week"] == week]
    if position: df = df[df["position"] == position]
    if team: df = df[df["team"] == team]
    if player_ids:
        ids = [x.strip() for x in player_ids.split(",")]
        df = df[df["player_id"].isin(ids)]
    return {"rows": df.head(5000).to_dict(orient="records")}  # capped for safety

@app.get("/predict")
def predict(season: Optional[int] = None, week: Optional[int] = None,
            position: Optional[str] = None, team: Optional[str] = None,
            player_ids: Optional[str] = Query(None, description="Comma-separated player_ids")):
    df = _load_features()
    model, feature_cols = _load_model()

    # filter
    if position: df = df[df["position"] == position]
    if team: df = df[df["team"] == team]
    if season is not None: df = df[df["season"] == season]
    if week is not None: df = df[df["week"] == week]

    if player_ids:
        ids = [x.strip() for x in player_ids.split(",")]
        df = df[df["player_id"].isin(ids)]

    # Keep latest row per player to act as prediction input
    df_latest = df.sort_values(["player_id","season","week"]).groupby("player_id").tail(1)
    X = df_latest[feature_cols]
    # If no rows after filtering, return empty predictions instead of 500
    if X.shape[0] == 0:
        return {"predictions": []}
    preds = model.predict(X)
    df_latest = df_latest.assign(pred_next_fp=preds)

    out = df_latest[["player_id","player_name","position","team","season","week","lag1_fp","roll3_fp","usage_share","team_pass_play_pct","pred_next_fp"]]            .sort_values("pred_next_fp", ascending=False)            .to_dict(orient="records")
    return {"predictions": out}
