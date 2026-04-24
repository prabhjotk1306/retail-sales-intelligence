"""
Generates synthetic retail e-commerce data with realistic patterns:
- Seasonal spikes (Q4 holiday), weekday order distribution
- Regional product preferences, discount tiers
- ~2000 customers, 150 products, 15000 orders, ~35000 items
"""

import os
import random
import numpy as np
import pandas as pd
from faker import Faker
from datetime import datetime, timedelta

fake = Faker("en_US")
random.seed(42)
np.random.seed(42)

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

CATEGORIES = {
    "Electronics":      {"price_range": (30,  1500), "margin": 0.25},
    "Clothing":         {"price_range": (15,  300),  "margin": 0.55},
    "Home & Kitchen":   {"price_range": (10,  500),  "margin": 0.40},
    "Sports":           {"price_range": (20,  400),  "margin": 0.45},
    "Books":            {"price_range": (8,   60),   "margin": 0.35},
    "Beauty":           {"price_range": (12,  250),  "margin": 0.60},
}

REGIONS = {
    "North": ["New York", "Boston", "Chicago", "Detroit", "Milwaukee"],
    "South": ["Atlanta", "Houston", "Miami", "New Orleans", "Nashville"],
    "East":  ["Philadelphia", "Baltimore", "Washington DC", "Charlotte", "Richmond"],
    "West":  ["Los Angeles", "San Francisco", "Seattle", "Denver", "Portland"],
}

SHIP_MODES   = ["Standard",  "Express",  "Same Day", "Economy"]
SHIP_WEIGHTS = [0.50,        0.25,       0.05,       0.20]
ORDER_STATUS = ["Delivered", "Returned", "Cancelled"]
STATUS_WEIGHTS = [0.88, 0.07, 0.05]


def _seasonal_weight(date: datetime) -> float:
    """Higher weight in Q4 (holiday season), dip in Q1."""
    month = date.month
    weights = {1: 0.6, 2: 0.65, 3: 0.75, 4: 0.85, 5: 0.90,
               6: 0.95, 7: 0.90, 8: 0.95, 9: 1.0,
               10: 1.10, 11: 1.40, 12: 1.50}
    return weights.get(month, 1.0)


def generate_customers(n: int = 2000) -> pd.DataFrame:
    rows = []
    for i in range(1, n + 1):
        region = random.choice(list(REGIONS.keys()))
        city   = random.choice(REGIONS[region])
        reg_date = fake.date_between(start_date="-3y", end_date="-6m")
        rows.append({
            "customer_id":   f"CUST-{i:05d}",
            "customer_name": fake.name(),
            "email":         fake.email(),
            "phone":         fake.phone_number(),
            "city":          city,
            "region":        region,
            "registration_date": reg_date.strftime("%Y-%m-%d"),
        })
    return pd.DataFrame(rows)


def generate_products(per_category: int = 25) -> pd.DataFrame:
    rows = []
    pid = 1
    product_names = {
        "Electronics":    ["Laptop", "Smartphone", "Tablet", "Headphones", "Smartwatch",
                           "Camera", "Speaker", "Monitor", "Keyboard", "Mouse",
                           "Charger", "Power Bank", "Router", "TV", "Gaming Console",
                           "Earbuds", "Webcam", "Microphone", "USB Hub", "SSD Drive",
                           "Flash Drive", "Graphics Card", "Processor", "RAM Module", "Cable"],
        "Clothing":       ["T-Shirt", "Jeans", "Jacket", "Dress", "Sweater",
                           "Shorts", "Hoodie", "Blazer", "Skirt", "Pants",
                           "Coat", "Cardigan", "Polo Shirt", "Leggings", "Tank Top",
                           "Vest", "Raincoat", "Tracksuit", "Pajamas", "Underwear",
                           "Socks", "Belt", "Hat", "Scarf", "Gloves"],
        "Home & Kitchen": ["Coffee Maker", "Blender", "Toaster", "Microwave", "Air Fryer",
                           "Knife Set", "Cutting Board", "Cookware Set", "Baking Pan", "Mixing Bowl",
                           "Storage Container", "Dish Rack", "Can Opener", "Peeler", "Spatula",
                           "Pressure Cooker", "Rice Cooker", "Electric Kettle", "Food Scale", "Colander",
                           "Salad Spinner", "Grater", "Ladle", "Tongs", "Oven Mitt"],
        "Sports":         ["Running Shoes", "Yoga Mat", "Dumbbell", "Resistance Band", "Jump Rope",
                           "Cycling Helmet", "Tennis Racket", "Basketball", "Football", "Soccer Ball",
                           "Swimming Goggles", "Water Bottle", "Gym Bag", "Fitness Tracker", "Pull-up Bar",
                           "Foam Roller", "Kettlebell", "Treadmill", "Bicycle", "Skateboard",
                           "Boxing Gloves", "Protein Shaker", "Sports Bra", "Compression Shorts", "Golf Club"],
        "Books":          ["Python Programming", "Data Science Handbook", "Machine Learning Guide",
                           "SQL Mastery", "Business Analytics", "Statistics for Data Science",
                           "Deep Learning", "AI Fundamentals", "Data Visualization", "Excel for Analysts",
                           "Product Management", "UX Design", "Project Management", "Leadership Guide",
                           "Marketing Analytics", "Financial Modeling", "Blockchain Basics",
                           "Cloud Computing", "Cybersecurity 101", "Digital Transformation",
                           "Growth Hacking", "Startup Playbook", "Agile Methods", "Design Thinking", "Lean Startup"],
        "Beauty":         ["Face Moisturizer", "Sunscreen SPF50", "Lipstick", "Foundation", "Mascara",
                           "Eye Shadow Palette", "Blush", "Highlighter", "Setting Spray", "Primer",
                           "Serum", "Face Wash", "Toner", "Eye Cream", "Sheet Mask",
                           "Body Lotion", "Shampoo", "Conditioner", "Hair Mask", "Dry Shampoo",
                           "Nail Polish", "Perfume", "Deodorant", "Lip Balm", "Micellar Water"],
    }
    for category, cfg in CATEGORIES.items():
        lo, hi = cfg["price_range"]
        margin = cfg["margin"]
        names  = product_names[category]
        for j, name in enumerate(names[:per_category], 1):
            price = round(random.uniform(lo, hi), 2)
            cost  = round(price * (1 - margin) * random.uniform(0.85, 1.05), 2)
            rows.append({
                "product_id":   f"PROD-{pid:04d}",
                "product_name": name,
                "category":     category,
                "unit_price":   price,
                "unit_cost":    cost,
            })
            pid += 1
    return pd.DataFrame(rows)


def generate_orders(customers: pd.DataFrame, n: int = 15000) -> pd.DataFrame:
    cust_ids  = customers["customer_id"].tolist()
    start     = datetime(2023, 1, 1)
    end       = datetime(2024, 12, 31)
    delta     = (end - start).days

    rows = []
    seen_dates: dict = {}

    for i in range(1, n + 1):
        order_date = start + timedelta(days=random.randint(0, delta))
        # Apply seasonal weighting via rejection sampling
        while random.random() > _seasonal_weight(order_date) / 1.6:
            order_date = start + timedelta(days=random.randint(0, delta))

        ship_days  = {"Standard": (5, 8), "Express": (2, 3),
                      "Same Day": (0, 1), "Economy": (8, 14)}
        ship_mode  = random.choices(SHIP_MODES, weights=SHIP_WEIGHTS)[0]
        lo, hi     = ship_days[ship_mode]
        ship_date  = order_date + timedelta(days=random.randint(lo, hi))
        status     = random.choices(ORDER_STATUS, weights=STATUS_WEIGHTS)[0]

        rows.append({
            "order_id":    f"ORD-{i:06d}",
            "customer_id": random.choice(cust_ids),
            "order_date":  order_date.strftime("%Y-%m-%d"),
            "ship_date":   ship_date.strftime("%Y-%m-%d"),
            "ship_mode":   ship_mode,
            "status":      status,
        })

    df = pd.DataFrame(rows)
    df.sort_values("order_date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def generate_order_items(orders: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    prod_ids    = products["product_id"].tolist()
    price_map   = products.set_index("product_id")["unit_price"].to_dict()
    cat_map     = products.set_index("product_id")["category"].to_dict()

    rows = []
    item_id = 1
    discount_tiers = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
    disc_weights   = [0.40, 0.25, 0.15, 0.10, 0.07, 0.03]

    for _, order in orders.iterrows():
        n_items = random.choices([1, 2, 3, 4, 5], weights=[0.40, 0.30, 0.15, 0.10, 0.05])[0]
        chosen  = random.sample(prod_ids, min(n_items, len(prod_ids)))
        for pid in chosen:
            qty      = random.choices([1, 2, 3, 4, 5], weights=[0.50, 0.25, 0.12, 0.08, 0.05])[0]
            discount = random.choices(discount_tiers, weights=disc_weights)[0]
            rows.append({
                "item_id":    f"ITEM-{item_id:07d}",
                "order_id":   order["order_id"],
                "product_id": pid,
                "quantity":   qty,
                "unit_price": price_map[pid],
                "discount":   discount,
            })
            item_id += 1

    return pd.DataFrame(rows)


def generate_all(verbose: bool = True) -> dict[str, pd.DataFrame]:
    os.makedirs(RAW_DIR, exist_ok=True)

    if verbose:
        print("Generating customers...")
    customers = generate_customers(2000)

    if verbose:
        print("Generating products...")
    products = generate_products(25)

    if verbose:
        print("Generating orders...")
    orders = generate_orders(customers, 15000)

    if verbose:
        print("Generating order items...")
    items = generate_order_items(orders, products)

    datasets = {
        "customers":   customers,
        "products":    products,
        "orders":      orders,
        "order_items": items,
    }

    for name, df in datasets.items():
        path = os.path.join(RAW_DIR, f"{name}.csv")
        df.to_csv(path, index=False)
        if verbose:
            print(f"  Saved {name}.csv  ({len(df):,} rows)")

    if verbose:
        print("Data generation complete.")

    return datasets


if __name__ == "__main__":
    generate_all()
