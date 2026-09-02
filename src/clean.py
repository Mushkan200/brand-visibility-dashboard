import pandas as pd
import numpy as np
from src.config import CSV_DATASET_PATH, PROCESSED_DATA_DIR
import os

# Assumption: API prices are in USD (from Google Shopping US); CSV prices are in INR.
# Common currency for the merged dataset: INR
USD_TO_INR_RATE = 83


def load_csv_dataset():
    """Load the provided dirty CSV dataset."""
    return pd.read_csv(CSV_DATASET_PATH)


def clean_price_column(df):
    """Replace invalid price strings and convert to numeric (already in INR)."""
    df = df.copy()
    df['price'] = df['price'].replace('Not Available', np.nan)
    df['price'] = pd.to_numeric(df['price'], errors='coerce')
    return df


def clean_reviews_column(df):
    """Convert reviews to numeric (int)."""
    df = df.copy()
    df['reviews'] = pd.to_numeric(df['reviews'], errors='coerce')
    return df


def standardize_platform(df):
    """Fix casing inconsistencies in platform names."""
    df = df.copy()
    df['platform'] = df['platform'].str.strip().str.title()
    return df


def drop_exact_duplicates(df):
    """Remove only full-row exact duplicates."""
    before = len(df)
    df = df.drop_duplicates()
    after = len(df)
    print(f"Dropped {before - after} exact duplicate rows.")
    return df


def clean_csv_dataset():
    """Run the full cleaning pipeline on the CSV dataset."""
    df = load_csv_dataset()
    print(f"Loaded {len(df)} rows from CSV.")

    df = clean_price_column(df)
    df = clean_reviews_column(df)
    df = standardize_platform(df)
    df = drop_exact_duplicates(df)

    before_price_drop = len(df)
    df = df.dropna(subset=['price'])
    print(f"Dropped {before_price_drop - len(df)} rows with missing price.")

    # Rating can legitimately be missing (no reviews yet) — keep, but flag it
    df['has_rating'] = df['rating'].notna()
    print(f"Rows with no rating yet: {(~df['has_rating']).sum()} (kept, flagged)")

    print(f"Final cleaned CSV shape: {df.shape}")

    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    output_path = os.path.join(PROCESSED_DATA_DIR, "cleaned_csv_dataset.csv")
    df.to_csv(output_path, index=False)
    print(f"Saved cleaned CSV to {output_path}")

    return df

def standardize_text(df):
    """Clean whitespace/formatting noise in title."""
    df = df.copy()
    df['title'] = df['title'].str.strip().str.replace(r'\s+', ' ', regex=True)
    return df


def bucket_platforms(df, top_n=10):
    """Keep the top N platforms by frequency; group the rest as 'Other'."""
    df = df.copy()
    top_platforms = df['platform'].value_counts().nlargest(top_n).index
    df['platform'] = df['platform'].where(df['platform'].isin(top_platforms), 'Other')
    return df


def fill_delivery(df):
    """Fill missing delivery info with 'Unknown' instead of dropping."""
    df = df.copy()
    df['delivery'] = df['delivery'].fillna('Unknown')
    return df


def flag_missing_reviews(df):
    """Flag rows with no review count, similar to has_rating."""
    df = df.copy()
    df['has_reviews'] = df['reviews'].notna()
    return df


def cap_price_outliers(df, multiplier=1.5):
    """Cap price outliers per keyword using the IQR method."""
    df = df.copy()
    grouped = df.groupby('keyword')['price']
    q1 = grouped.transform(lambda x: x.quantile(0.25))
    q3 = grouped.transform(lambda x: x.quantile(0.75))
    iqr = q3 - q1
    lower = (q1 - multiplier * iqr).clip(lower=0)
    upper = q3 + multiplier * iqr
    df['price'] = df['price'].clip(lower=lower, upper=upper)
    return df


def remove_merged_duplicates(df):
    """Drop duplicates on title + platform + keyword across the merged data."""
    before = len(df)
    df = df.drop_duplicates(subset=['title', 'platform', 'keyword'])
    print(f"Dropped {before - len(df)} merged-level duplicates.")
    return df


def finalize_cleaning():
    """Run the full cleaning checklist on the merged dataset."""
    from src.config import PROCESSED_DATA_DIR, OUTLIER_IQR_MULTIPLIER
    import os

    path = os.path.join(PROCESSED_DATA_DIR, "merged_dataset.csv")
    df = pd.read_csv(path)
    print(f"Loaded merged dataset: {df.shape}")

    df = standardize_text(df)
    df = bucket_platforms(df, top_n=10)
    df = fill_delivery(df)
    df = flag_missing_reviews(df)
    df = remove_merged_duplicates(df)
    df = cap_price_outliers(df, multiplier=OUTLIER_IQR_MULTIPLIER)

    df['reviews'] = df['reviews'].astype('Int64')
    df['position'] = df['position'].astype('Int64')

    print(f"\nFinal cleaned shape: {df.shape}")
    print(f"Unique platforms after bucketing: {df['platform'].nunique()}")
    print(df['platform'].value_counts())

    output_path = os.path.join(PROCESSED_DATA_DIR, "clean_dataset.csv")
    df.to_csv(output_path, index=False)
    print(f"\nSaved final clean dataset to {output_path}")

    return df

if __name__ == "__main__":
    finalize_cleaning()


if __name__ == "__main__":
    clean_csv_dataset()