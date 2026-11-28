import os
import pandas as pd

RAW_PATHS = [
    "data/raw/online_retail_II.csv",
    "../online_retail_ii/online_retail_II.csv",
    "online_retail_ii/online_retail_II.csv",
]


def resolve_raw_data_path(path=None):
    """Find the path to online_retail_II.csv."""
    if path is not None:
        if os.path.exists(path):
            return path
        raise FileNotFoundError(f"File not found: {path}")

    for candidate in RAW_PATHS:
        if os.path.exists(candidate):
            return candidate

    raise FileNotFoundError(
        "Could not find 'online_retail_II.csv'. Put it in 'data/raw/online_retail_II.csv'."
    )


def load_raw_data(path=None):
    """Load the raw CSV file."""
    return pd.read_csv(resolve_raw_data_path(path))


def audit_raw_data(df):
    """Count main data quality issues in the raw dataset."""
    inv = df["Invoice"].astype(str)
    after_dedup_cust = df.drop_duplicates().dropna(subset=["Customer ID"])
    non_product_rows = (~after_dedup_cust["StockCode"].astype(str).str[0].str.isdigit()).sum()

    rows = [
        ("Total raw rows", len(df)),
        ("Exact duplicate rows", int(df.duplicated().sum())),
        ("Missing Customer ID", int(df["Customer ID"].isna().sum())),
        ("Missing Description", int(df["Description"].isna().sum())),
        ("Bad-debt adjustments (Invoice 'A')", int(inv.str.startswith("A").sum())),
        ("Cancellations / returns (Invoice 'C')", int(inv.str.startswith("C").sum())),
        ("Non-positive Price (<= 0)", int((df["Price"] <= 0).sum())),
        ("Non-positive Quantity (<= 0)", int((df["Quantity"] <= 0).sum())),
        ("Non-product StockCode (post dedup & Customer ID)", int(non_product_rows)),
    ]
    return pd.DataFrame(rows, columns=["Check", "Count"])


def clean_transactions(df):
    """Clean raw transactions by removing duplicates and non-product rows."""
    data = df.drop_duplicates()
    data = data[~data["Invoice"].astype(str).str.startswith("A")]
    data = data.dropna(subset=["Customer ID"])
    data = data[data["StockCode"].astype(str).str[0].str.isdigit()]
    data = data[data["Price"] > 0].copy()

    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])
    data["Total"] = data["Quantity"] * data["Price"]
    return data


def build_customer_dataset(data, horizon_days=180):
    """Split data by time (Time Split) and build customer features, LTV, and Churn."""
    cutoff_date = data["InvoiceDate"].max() - pd.DateOffset(days=horizon_days)
    past = data[data["InvoiceDate"] <= cutoff_date]
    future = data[data["InvoiceDate"] > cutoff_date]

    past_sales = past[~past["Invoice"].astype(str).str.startswith("C")]
    past_cancels = past[past["Invoice"].astype(str).str.startswith("C")]

    customers = past_sales.groupby("Customer ID").agg(
        orders_count=("Invoice", "nunique"),
        first_date=("InvoiceDate", "min"),
        last_date=("InvoiceDate", "max"),
        Country=("Country", "first"),
    )

    net_past = past.groupby("Customer ID").agg(
        past_rev=("Total", "sum"),
        net_items=("Quantity", "sum"),
    )
    customers = customers.join(net_past, on="Customer ID")

    customers["cancel_count"] = past_cancels.groupby("Customer ID")["Invoice"].nunique()
    customers["cancel_count"] = customers["cancel_count"].fillna(0).astype(int)

    customers = customers[(customers["past_rev"] > 0) & (customers["net_items"] > 0)].copy()

    customers["avg_check"] = customers["past_rev"] / customers["orders_count"]
    customers["avg_items_per_order"] = customers["net_items"] / customers["orders_count"]
    customers["lifetime"] = (customers["last_date"] - customers["first_date"]).dt.days
    customers["recency_days"] = (cutoff_date - customers["last_date"]).dt.days
    customers = customers.drop(columns=["last_date", "first_date"])

    recent = past[past["InvoiceDate"] > cutoff_date - pd.DateOffset(days=horizon_days)]
    recent_sales = recent[~recent["Invoice"].astype(str).str.startswith("C")]
    customers["rev_last_180d"] = recent.groupby("Customer ID")["Total"].sum().clip(lower=0)
    customers["rev_last_180d"] = customers["rev_last_180d"].fillna(0)
    customers["orders_last_180d"] = recent_sales.groupby("Customer ID")["Invoice"].nunique()
    customers["orders_last_180d"] = customers["orders_last_180d"].fillna(0).astype(int)
    customers["n_unique_products"] = past_sales.groupby("Customer ID")["StockCode"].nunique()

    future_sales = future[~future["Invoice"].astype(str).str.startswith("C")]
    customers["LTV"] = future.groupby("Customer ID")["Total"].sum().clip(lower=0)
    customers["LTV"] = customers["LTV"].fillna(0)

    active = future_sales["Customer ID"].unique()
    customers["Churn"] = (~customers.index.isin(active)).astype(int)

    top5 = customers["Country"].value_counts().head(5).index
    customers.loc[~customers["Country"].isin(top5), "Country"] = "Other"

    return customers, cutoff_date
