import requests
import json
import os
from datetime import datetime
from src.config import SERPAPI_KEY, KEYWORDS, RAW_DATA_DIR

SERPAPI_URL = "https://serpapi.com/search"
RESULTS_PER_KEYWORD = 120
RESULTS_PER_PAGE = 40  # observed page size from SerpApi google_shopping


def fetch_products_for_keyword(keyword, start=0):
    """Call SerpApi's Google Shopping engine for a single keyword/page."""
    params = {
        "engine": "google_shopping",
        "q": keyword,
        "api_key": SERPAPI_KEY,
        "start": start,
    }
    response = requests.get(SERPAPI_URL, params=params)
    response.raise_for_status()
    return response.json()


def extract_product_fields(raw_result, keyword):
    """Pull out the fields we care about from one page's results."""
    products = []
    shopping_results = raw_result.get("shopping_results", [])

    for item in shopping_results:
        extracted_price = item.get("extracted_price")
        extracted_old_price = item.get("extracted_old_price")

        discount_pct = None
        if extracted_price is not None and extracted_old_price:
            discount_pct = round(
                (extracted_old_price - extracted_price) / extracted_old_price * 100, 2
            )

        products.append({
            "keyword": keyword,
            "title": item.get("title"),
            "price": extracted_price,
            "old_price": extracted_old_price,
            "discount_pct": discount_pct,
            "rating": item.get("rating"),
            "reviews": item.get("reviews"),
            "platform": item.get("source"),
            "position": item.get("position"),
            "delivery": item.get("delivery"),
            "product_link": item.get("product_link"),
        })
    return products


def fetch_all_pages_for_keyword(keyword, target_count=RESULTS_PER_KEYWORD):
    """Paginate through a keyword's results until target_count is reached."""
    all_products = []
    start = 0

    while len(all_products) < target_count:
        raw_result = fetch_products_for_keyword(keyword, start=start)
        products = extract_product_fields(raw_result, keyword)

        if not products:
            print(f"  No more results after {len(all_products)} products.")
            break

        all_products.extend(products)
        print(f"  Page start={start}: +{len(products)} products (total: {len(all_products)})")
        start += RESULTS_PER_PAGE

    return all_products[:target_count]


def run_extraction():
    """Loop through all keywords, paginate each to 120 products, save output."""
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    all_products = []

    for keyword in KEYWORDS:
        print(f"Fetching results for: {keyword}")
        products = fetch_all_pages_for_keyword(keyword)
        all_products.extend(products)
        print(f"  -> {len(products)} total products for '{keyword}'\n")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(RAW_DATA_DIR, f"api_raw_data_{timestamp}.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_products, f, indent=2)

    print(f"\nSaved {len(all_products)} total products to {output_path}")
    return all_products


if __name__ == "__main__":
    run_extraction()