from pathlib import Path

APP_TITLE = "Shopify Ecommerce EDA + ML Lab"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "shopify_sales_dataset_ml_eda.csv"
RANDOM_STATE = 42

REQUIRED_COLUMNS = [
    "order_id",
    "order_date",
    "customer_id",
    "product_id",
    "product_category",
    "product_price",
    "discount_percent",
    "quantity",
    "customer_country",
    "traffic_source",
    "payment_method",
    "shipping_cost",
    "rating",
    "is_returned",
    "discounted_price",
    "revenue",
    "profit",
]

CATEGORICAL_COLUMNS = [
    "product_category",
    "customer_country",
    "traffic_source",
    "payment_method",
]

NUMERIC_COLUMNS = [
    "product_price",
    "discount_percent",
    "quantity",
    "shipping_cost",
    "rating",
    "discounted_price",
    "revenue",
    "profit",
]

LEAKAGE_COLUMNS_BY_TASK = {
    "return_prediction": ["is_returned", "discounted_price", "revenue", "profit"],
    "profit_prediction": ["profit", "revenue", "discounted_price"],
}
