import os, joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from app.shared.config import FEATURES_PATH, MODEL_PATH

TARGET = "fantasy_points_next"

def load_features():
    if not os.path.exists(FEATURES_PATH):
        raise SystemExit("No features file found. Run `make features`.")
    return pd.read_parquet(FEATURES_PATH)

def train():
    df = load_features().copy()
    # Create next-week target per player
    df[TARGET] = df.groupby("player_id")["fantasy_points"].shift(-1)
    df = df.dropna(subset=[TARGET])

    feature_cols = ["lag1_fp","roll3_fp","usage_share","team_pass_play_pct"]
    X = df[feature_cols]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=42)

    model = RandomForestRegressor(n_estimators=250, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("R^2:", round(r2_score(y_test, y_pred), 3), "MAE:", round(mean_absolute_error(y_test, y_pred), 3))

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"model": model, "feature_cols": feature_cols}, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")

if __name__ == "__main__":
    train()
