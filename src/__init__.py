"""Smart Canteen AI - core package (data, ML pipeline, analytics)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "canteen_sales.csv"
MODEL_PATH = ROOT / "models" / "demand_pipeline.pkl"
META_PATH = ROOT / "models" / "model_meta.json"
CSS_PATH = ROOT / "assets" / "style.css"
