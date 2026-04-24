"""
UCI Online Retail Dataset Loader
Source: https://archive.ics.uci.edu/ml/datasets/online+retail
Covers Dec 2010 – Dec 2011, ~500K transactions from a UK gift wholesaler.

Cleans and maps to the project schema:
  customers   → CustomerID + Country
  products    → StockCode + Description + derived category
  orders      → InvoiceNo (C-prefix = Returned)
  order_items → InvoiceNo x StockCode line items
"""

import os
import re
import numpy as np
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

# ------------------------------------------------------------------ #
#  Category classifier from product description                        #
# ------------------------------------------------------------------ #
CATEGORY_RULES = [
    ("Lighting & Candles",  r"CANDLE|LIGHT|LAMP|LANTERN|HOLDER|TEALIGHT|NIGHTLIGHT"),
    ("Kitchenware",         r"\bMUG\b|CUP|GLASS|PLATE|BOWL|TEAPOT|JUG|COASTER|BOTTLE|FLASK"),
    ("Bags & Accessories",  r"\bBAG\b|TOTE|PURSE|WALLET|POUCH|HANDBAG|BACKPACK"),
    ("Stationery",          r"CARD|WRAP|PAPER|STICKER|NOTEPAD|PEN|PENCIL|RULER|DIARY|BOOK"),
    ("Home Textiles",       r"CUSHION|PILLOW|THROW|TOWEL|BLANKET|APRON|NAPKIN|CLOTH"),
    ("Home Decor",          r"FRAME|CLOCK|MIRROR|VASE|ORNAMENT|SIGN|PLAQUE|BUNTING|BANNER"),
    ("Toys & Games",        r"\bTOY\b|GAME|PUZZLE|DOLL|TEDDY|BALLOON|PUPPET"),
    ("Jewellery",           r"JEWEL|NECKLACE|RING|BRACELET|EARRING|BROOCH|CHARM"),
    ("Garden & Outdoor",    r"GARDEN|OUTDOOR|PLANT|FLOWER|BIRD|BUTTERFLY|WATERING"),
]

def _classify(desc: str) -> str:
    if not isinstance(desc, str):
        return "Gifts & Novelties"
    d = desc.upper()
    for cat, pattern in CATEGORY_RULES:
        if re.search(pattern, d):
            return cat
    return "Gifts & Novelties"


# Brazilian/general state → region mapping (UK-focused here)
COUNTRY_TO_REGION = {
    "United Kingdom": "United Kingdom",
    "Germany":        "Europe",
    "France":         "Europe",
    "EIRE":           "Europe",
    "Netherlands":    "Europe",
    "Belgium":        "Europe",
    "Switzerland":    "Europe",
    "Spain":          "Europe",
    "Portugal":       "Europe",
    "Italy":          "Europe",
    "Austria":        "Europe",
    "Norway":         "Europe",
    "Denmark":        "Europe",
    "Finland":        "Europe",
    "Sweden":         "Europe",
    "Cyprus":         "Europe",
    "Greece":         "Europe",
    "Malta":          "Europe",
    "Poland":         "Europe",
    "Lithuania":      "Europe",
    "Czech Republic": "Europe",
    "Iceland":        "Europe",
    "USA":            "North America",
    "Canada":         "North America",
    "Australia":      "Asia-Pacific",
    "Japan":          "Asia-Pacific",
    "Singapore":      "Asia-Pacific",
    "Hong Kong":      "Asia-Pacific",
    "Israel":         "Middle East & Africa",
    "South Africa":   "Middle East & Africa",
    "Bahrain":        "Middle East & Africa",
    "UAE":            "Middle East & Africa",
    "Saudi Arabia":   "Middle East & Africa",
    "Lebanon":        "Middle East & Africa",
    "Brazil":         "Latin America",
}


def load_and_clean(verbose: bool = True) -> dict[str, pd.DataFrame]:
    path = os.path.join(RAW_DIR, "online_retail.xlsx")
    if not os.path.exists(path):
        raise FileNotFoundError(
            "data/raw/online_retail.xlsx not found. "
            "Run: python -c \"import urllib.request; urllib.request.urlretrieve("
            "'https://archive.ics.uci.edu/ml/machine-learning-databases/00352/Online%%20Retail.xlsx',"
            " 'data/raw/online_retail.xlsx')\""
        )

    if verbose:
        print("  Reading Excel file (this takes ~20s)...")
    raw = pd.read_excel(path, dtype={"CustomerID": str, "InvoiceNo": str})

    if verbose:
        print(f"  Raw rows: {len(raw):,}")

    # ---- Basic cleaning -------------------------------------------- #
    # Drop rows with no CustomerID (guest checkouts)
    raw = raw[raw["CustomerID"].notna()].copy()
    raw["CustomerID"] = raw["CustomerID"].str.strip().str.replace(r"\.0$", "", regex=True)

    # Drop rows with missing/bad descriptions
    raw = raw[raw["Description"].notna()].copy()
    raw["Description"] = raw["Description"].str.strip().str.title()

    # Drop rows with non-positive unit price
    raw = raw[raw["UnitPrice"] > 0].copy()

    # Cancelled invoices start with 'C'
    raw["is_cancelled"] = raw["InvoiceNo"].str.startswith("C")

    # For returns (C-invoices): quantity is negative — flip to positive
    raw["Quantity"] = raw["Quantity"].abs()

    # Keep only rows with positive quantity
    raw = raw[raw["Quantity"] > 0].copy()

    if verbose:
        print(f"  Clean rows: {len(raw):,}")

    # ---------------------------------------------------------------- #
    #  PRODUCTS                                                          #
    # ---------------------------------------------------------------- #
    # For each StockCode use the most common description
    desc_mode = (
        raw[~raw["is_cancelled"]]
        .groupby("StockCode")["Description"]
        .agg(lambda x: x.mode().iloc[0] if len(x.mode()) else x.iloc[0])
        .reset_index()
        .rename(columns={"Description": "product_name"})
    )

    # Median price per product (from non-cancelled)
    price_med = (
        raw[~raw["is_cancelled"]]
        .groupby("StockCode")["UnitPrice"]
        .median()
        .reset_index()
        .rename(columns={"UnitPrice": "unit_price"})
    )

    products = desc_mode.merge(price_med, on="StockCode")
    products["product_id"] = products["StockCode"]
    products["category"]   = products["product_name"].apply(_classify)
    # Estimate cost at 55–70% of price (typical retail markup)
    np.random.seed(42)
    margin_rate = np.random.uniform(0.55, 0.70, len(products))
    products["unit_cost"] = (products["unit_price"] * margin_rate).round(2)
    products = products[["product_id", "product_name", "category",
                          "unit_price", "unit_cost"]]

    if verbose:
        print(f"  Products: {len(products):,}  |  Categories: {products['category'].nunique()}")

    # ---------------------------------------------------------------- #
    #  CUSTOMERS                                                         #
    # ---------------------------------------------------------------- #
    first_seen = (
        raw.groupby("CustomerID")["InvoiceDate"]
        .min()
        .reset_index()
        .rename(columns={"InvoiceDate": "registration_date"})
    )
    country_map = (
        raw.groupby("CustomerID")["Country"]
        .agg(lambda x: x.mode().iloc[0])
        .reset_index()
    )
    customers = first_seen.merge(country_map, on="CustomerID")
    customers["customer_id"]        = customers["CustomerID"]
    customers["customer_name"]      = "Customer " + customers["CustomerID"]
    customers["email"]              = customers["CustomerID"] + "@retail.example.com"
    customers["city"]               = customers["Country"]
    customers["region"]             = customers["Country"].map(COUNTRY_TO_REGION).fillna("Other")
    customers["registration_date"]  = customers["registration_date"].dt.strftime("%Y-%m-%d")
    customers = customers[["customer_id", "customer_name", "email",
                            "city", "region", "registration_date"]]

    if verbose:
        print(f"  Customers: {len(customers):,}  |  Regions: {customers['region'].nunique()}")

    # ---------------------------------------------------------------- #
    #  ORDERS                                                            #
    # ---------------------------------------------------------------- #
    order_base = (
        raw.groupby("InvoiceNo")
        .agg(
            customer_id=("CustomerID", "first"),
            order_date=("InvoiceDate", "first"),
            is_cancelled=("is_cancelled", "first"),
        )
        .reset_index()
        .rename(columns={"InvoiceNo": "order_id"})
    )
    order_base["order_date"] = pd.to_datetime(order_base["order_date"]).dt.strftime("%Y-%m-%d")

    # Ship date = order_date + 2–5 business days
    np.random.seed(42)
    ship_offsets = np.random.randint(2, 6, len(order_base))
    order_base["ship_date"] = (
        pd.to_datetime(order_base["order_date"]) +
        pd.to_timedelta(ship_offsets, unit="D")
    ).dt.strftime("%Y-%m-%d")

    order_base["ship_mode"] = "Standard"
    order_base["status"]    = order_base["is_cancelled"].map(
        {True: "Returned", False: "Delivered"})
    orders = order_base[["order_id", "customer_id", "order_date",
                          "ship_date", "ship_mode", "status"]]

    # Keep only orders from valid customers (have CustomerID)
    orders = orders[orders["customer_id"].isin(customers["customer_id"])].copy()

    if verbose:
        print(f"  Orders: {len(orders):,}  |  Delivered: {(orders['status']=='Delivered').sum():,}  |  Returned: {(orders['status']=='Returned').sum():,}")

    # ---------------------------------------------------------------- #
    #  ORDER ITEMS                                                       #
    # ---------------------------------------------------------------- #
    valid_orders   = set(orders["order_id"])
    valid_products = set(products["product_id"])

    items = raw[
        raw["InvoiceNo"].isin(valid_orders) &
        raw["StockCode"].isin(valid_products)
    ].copy()

    items = items.reset_index(drop=True)
    items["item_id"]    = "ITEM-" + items.index.astype(str).str.zfill(7)
    items["order_id"]   = items["InvoiceNo"]
    items["product_id"] = items["StockCode"]
    items["quantity"]   = items["Quantity"]
    items["unit_price"] = items["UnitPrice"]
    items["discount"]   = 0.0

    order_items = items[["item_id", "order_id", "product_id",
                          "quantity", "unit_price", "discount"]]

    if verbose:
        print(f"  Order items: {len(order_items):,}")

    # ---------------------------------------------------------------- #
    #  Save CSVs                                                         #
    # ---------------------------------------------------------------- #
    os.makedirs(RAW_DIR, exist_ok=True)
    datasets = {
        "customers":   customers,
        "products":    products,
        "orders":      orders,
        "order_items": order_items,
    }
    for name, df in datasets.items():
        out = os.path.join(RAW_DIR, f"{name}.csv")
        df.to_csv(out, index=False)
        if verbose:
            print(f"  Saved {name}.csv  ({len(df):,} rows)")

    return datasets


if __name__ == "__main__":
    load_and_clean(verbose=True)
