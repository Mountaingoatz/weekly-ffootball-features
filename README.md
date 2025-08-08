# NFL 90s Grit – Full‑Stack Analytics Starter

> One‑shot with GPT‑5 from a single sentence prompt.

![Dashboard screenshot](docs/screenshot.png)

End‑to‑end app that:
1) Ingests weekly player stats
2) Runs EDA & feature engineering (+ simple ML)
3) Serves an API
4) Displays an interactive dashboard with a gritty 90s football vibe

## Quickstart

```bash
# 1) Create environment
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) Ingest + features + train (example seasons 2023-2024)
make ingest SEASONS="2023 2024"
make features
make train

# 3) Run API (on :8000) and Dashboard (on :8501)
make api
make dashboard
```

## What’s inside
- **Data source:** [`nfl_data_py`](https://github.com/nflverse/nfl_data_py) (weekly player stats).
- **Storage:** Parquet files in `data/` (easy to swap for DuckDB/Postgres later).
- **ML:** Scikit‑learn model to predict *next‑week fantasy points* from rolling features and usage.
- **API:** FastAPI endpoints for features/predictions.
- **UI:** Streamlit + Plotly with a 90s CRT/locker‑room aesthetic.

## Make targets
```bash
make ingest SEASONS="2023 2024"   # downloads weekly stats parquet into data/raw/
make features                     # builds feature set into data/features/features.parquet
make train                        # trains model, saves to data/models/model.joblib
make api                          # runs FastAPI at http://localhost:8000
make dashboard                    # runs Streamlit at http://localhost:8501
```

## Notes
- If you’ve never used `nfl_data_py`, first install with `pip install nfl-data-py`.
- During the offseason or before Week 1, predictions will simply use the latest available week for each player.
- Theme/CSS is in `app/dashboard/assets/styles.css`. Tweak easily.

---

© You. MIT License for this starter.
