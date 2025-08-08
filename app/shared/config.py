import os
from dotenv import load_dotenv
load_dotenv()

DATA_DIR = os.getenv("DATA_DIR", "./data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
FEATURES_PATH = os.getenv("FEATURES_PATH", os.path.join(DATA_DIR, "features", "features.parquet"))
MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(DATA_DIR, "models", "model.joblib"))
