import os
from dotenv import load_dotenv

load_dotenv()

SERPAPI_KEY = os.getenv("SERPAPI_KEY")

if not SERPAPI_KEY:
    raise ValueError("SERPAPI_KEY not found. Please set it in your .env file.")

KEYWORDS = [
    "wireless earbuds",
    "running shoes",
    "laptop bag",
    "smart watch",
    "bluetooth speaker",
    "gaming mouse",
    "yoga mat",
    "coffee maker",
    "backpack",
    "sunglasses",
    "office chair",
    "power bank",
]

PLATFORMS = ["Amazon", "Walmart", "Google Shopping"]

RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
DB_PATH = "database/brand_visibility.db"
CSV_DATASET_PATH = "data/raw/brand_dirty_dataset.csv"

OUTLIER_IQR_MULTIPLIER = 1.5
TOP_N_POSITION = 10