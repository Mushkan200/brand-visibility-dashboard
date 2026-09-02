import pandas as pd
import re
from src.config import PROCESSED_DATA_DIR
import os


def clean_title_noise(df):
    """Remove leftover punctuation noise like '!!!' from titles."""
    df = df.copy()
    df['title'] = df['title'].str.replace(r'[!?]+$', '', regex=True).str.strip()
    return df

MULTI_WORD_BRANDS = {
    "New Balance": "New Balance",
    "Under Armour": "Under Armour",
}


def extract_brand(df):
    """Extract brand as the first word of the title, with overrides for known multi-word brands."""
    df = df.copy()

    def get_brand(title):
        for full_brand in MULTI_WORD_BRANDS:
            if title.startswith(full_brand):
                return full_brand
        return title.split()[0]

    df['brand'] = df['title'].apply(get_brand)
    return df

def compute_visibility_score(df):
    """
    Composite visibility score, computed ONLY for API rows (which have a real
    search ranking). CSV rows get null, since they were never actually ranked
    in a live search.
    """
    import numpy as np
    df = df.copy()

    df['visibility_score'] = np.nan
    api_mask = df['source'] == 'api'
    api_rows = df[api_mask]

    max_position = api_rows['position'].max()
    position_score = (max_position - api_rows['position'] + 1) / max_position

    rating_score = api_rows['rating'].fillna(0) / 5

    log_reviews = np.log1p(api_rows['reviews'].fillna(0))
    reviews_score = log_reviews / log_reviews.max()

    score = (
        position_score.fillna(0) * 0.5 +
        rating_score * 0.3 +
        reviews_score * 0.2
    ) * 100

    df.loc[api_mask, 'visibility_score'] = score.round(2)
    return df

def categorize_price_range(df, labels=None):
    """Bucket price into quartile-based ranges, per keyword."""
    df = df.copy()
    if labels is None:
        labels = ['Budget', 'Mid-Range', 'Premium', 'Luxury']

    def bucket(x):
        try:
            return pd.qcut(x, q=4, labels=labels, duplicates='drop')
        except ValueError:
            return pd.Series(['Mid-Range'] * len(x), index=x.index)

    df['price_range'] = df.groupby('keyword')['price'].transform(bucket)
    return df

def validate_discount_pct(df, min_valid=0, max_valid=90):
    """
    Discounts outside a sane range indicate corrupted old_price data
    from the source (e.g., old_price < price, or absurd values).
    Treat these as invalid and null them out.
    """
    df = df.copy()
    invalid_mask = (df['discount_pct'] < min_valid) | (df['discount_pct'] > max_valid)
    invalid_count = invalid_mask.sum()
    print(f"Nulling {invalid_count} invalid discount_pct values (outside {min_valid}-{max_valid}%).")
    df.loc[invalid_mask, 'discount_pct'] = pd.NA
    df.loc[invalid_mask, 'old_price'] = pd.NA
    return df

def run_feature_engineering():
    """Run the full feature engineering pipeline and save the final dataset."""
    import os
    from src.config import PROCESSED_DATA_DIR

    input_path = os.path.join(PROCESSED_DATA_DIR, "clean_dataset.csv")
    df = pd.read_csv(input_path)
    print(f"Loaded clean dataset: {df.shape}")

    df = clean_title_noise(df)
    df = extract_brand(df)
    df = compute_visibility_score(df)
    df = categorize_price_range(df)
    df = validate_discount_pct(df)

    print(f"\nFinal feature-engineered shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")

    output_path = os.path.join(PROCESSED_DATA_DIR, "final_dataset.csv")
    df.to_csv(output_path, index=False)
    print(f"Saved final dataset to {output_path}")

    return df


if __name__ == "__main__":
    run_feature_engineering()