import pandas as pd
import json
import glob
import os
from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

USD_TO_INR_RATE = 83


def load_latest_api_data():
    """Load the most recent API extraction JSON file."""
    files = sorted(glob.glob(os.path.join(RAW_DATA_DIR, "api_raw_data_*.json")))
    if not files:
        raise FileNotFoundError("No API raw data files found. Run extraction first.")
    latest = files[-1]
    print(f"Loading API data from: {latest}")
    with open(latest, encoding="utf-8") as f:
        data = json.load(f)
    return pd.DataFrame(data)


def load_cleaned_csv():
    """Load the cleaned CSV dataset."""
    path = os.path.join(PROCESSED_DATA_DIR, "cleaned_csv_dataset.csv")
    return pd.read_csv(path)


def prepare_api_dataframe(df):
    """Convert API data (USD) into the common schema, in INR."""
    df = df.copy()
    df['price'] = (df['price'] * USD_TO_INR_RATE).round(2)
    df['old_price'] = (df['old_price'] * USD_TO_INR_RATE).round(2)
    df['has_rating'] = df['rating'].notna()
    df['source'] = 'api'
    return df[['keyword', 'title', 'price', 'old_price', 'discount_pct',
               'rating', 'has_rating', 'reviews', 'platform', 'position',
               'delivery', 'source']]


def prepare_csv_dataframe(df):
    """Align the cleaned CSV data into the same common schema."""
    df = df.copy()
    df['old_price'] = pd.NA
    df['discount_pct'] = pd.NA
    df['position'] = pd.NA
    df['source'] = 'csv'
    return df[['keyword', 'title', 'price', 'old_price', 'discount_pct',
               'rating', 'has_rating', 'reviews', 'platform', 'position',
               'delivery', 'source']]


def merge_datasets():
    """Combine API and CSV datasets into one unified dataframe."""
    api_df = load_latest_api_data()
    csv_df = load_cleaned_csv()

    api_prepared = prepare_api_dataframe(api_df)
    csv_prepared = prepare_csv_dataframe(csv_df)

    print(f"API rows: {len(api_prepared)}, CSV rows: {len(csv_prepared)}")

    merged = pd.concat([api_prepared, csv_prepared], ignore_index=True)
    print(f"Merged shape: {merged.shape}")

    output_path = os.path.join(PROCESSED_DATA_DIR, "merged_dataset.csv")
    merged.to_csv(output_path, index=False)
    print(f"Saved merged dataset to {output_path}")

    return merged


if __name__ == "__main__":
    merge_datasets()