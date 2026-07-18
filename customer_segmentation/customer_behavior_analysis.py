#!/usr/bin/env python3
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats


sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)


def load_and_clean_transactions(filepath):
    print("--- Processing Transaction Data ---")

    tx_df = pd.read_excel(filepath)

    # Convert transaction dates
    if pd.api.types.is_numeric_dtype(tx_df["DATE"]):
        tx_df["DATE"] = pd.to_datetime(
            tx_df["DATE"],
            unit="D",
            origin="1899-12-30"
        )
    else:
        tx_df["DATE"] = pd.to_datetime(tx_df["DATE"])

    print(
        f"Date range: {tx_df['DATE'].min().strftime('%Y-%m-%d')} "
        f"to {tx_df['DATE'].max().strftime('%Y-%m-%d')}"
    )

    # Normalize product names
    tx_df["PROD_NAME_LOWER"] = (
        tx_df["PROD_NAME"]
        .fillna("")
        .str.lower()
    )

    # Remove salsa products
    initial_count = len(tx_df)

    tx_df = tx_df[
        ~tx_df["PROD_NAME_LOWER"].str.contains("salsa")
    ]

    print(
        f"Removed {initial_count - len(tx_df)} salsa transactions."
    )

    # Remove quantity outliers
    outliers = tx_df[tx_df["PROD_QTY"] >= 200]

    if not outliers.empty:
        print("Found commercial outlier(s):")
        print(
            outliers[
                [
                    "DATE",
                    "LYLTY_CARD_NBR",
                    "PROD_NAME",
                    "PROD_QTY",
                    "TOT_SALES",
                ]
            ]
        )

        outlier_cards = outliers["LYLTY_CARD_NBR"].unique()

        tx_df = tx_df[
            ~tx_df["LYLTY_CARD_NBR"].isin(outlier_cards)
        ]

        print(
            f"Removed loyalty cards: {outlier_cards}"
        )

    # Extract pack size
    tx_df["PACK_SIZE"] = (
        tx_df["PROD_NAME"]
        .str.extract(r"(\d+)[gG]", expand=False)
        .astype(float)
    )

    # Extract brand name
    tx_df["BRAND"] = (
        tx_df["PROD_NAME"]
        .fillna("")
        .str.split()
        .str[0]
        .str.upper()
    )

    brand_mapping = {
        "RED": "RRD",
        "NATURAL": "NURALS",
        "SNACKS": "CCs",
        "WW": "WOOLWORTHS",
        "SMITH": "SMITHS",
        "GRNWV": "GRAIN WAVES"
    }

    tx_df["BRAND"] = (
        tx_df["BRAND"]
        .replace(brand_mapping)
    )

    tx_df = tx_df.drop(
        columns=["PROD_NAME_LOWER"]
    )

    return tx_df


def check_missing_dates(tx_df, output_dir):

    print("\n--- Checking Missing Dates ---")

    tx_by_day = (
        tx_df
        .groupby("DATE")
        .size()
        .reset_index(name="TXN_COUNT")
    )

    full_calendar = pd.DataFrame(
        {
            "DATE": pd.date_range(
                start="2018-07-01",
                end="2019-06-30"
            )
        }
    )

    tx_by_day = (
        full_calendar
        .merge(
            tx_by_day,
            on="DATE",
            how="left"
        )
        .fillna(0)
    )

    missing_days = tx_by_day[
        tx_by_day["TXN_COUNT"] == 0
    ]

    print("Missing dates:")
    print(missing_days)

    plt.figure()

    sns.lineplot(
        data=tx_by_day,
        x="DATE",
        y="TXN_COUNT"
    )

    plt.title("Transactions Over Time")
    plt.xlabel("Day")
    plt.ylabel("Number of Transactions")

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "transactions_over_time.png"
        )
    )

    plt.close()


def load_and_clean_customers(filepath):

    print("\n--- Processing Customer Data ---")

    cust_df = pd.read_csv(filepath)

    print("Missing data summary:")
    print(cust_df.isnull().sum())

    return cust_df


def perform_segment_analysis(merged_df, output_dir):

    print("\n--- Running Segment Analysis ---")

    merged_df = merged_df.copy()

    sales_split = (
        merged_df
        .groupby(
            [
                "LIFESTAGE",
                "PREMIUM_CUSTOMER"
            ]
        )["TOT_SALES"]
        .sum()
        .unstack()
        .fillna(0)
    )

    plt.figure(figsize=(12, 6))

    sns.heatmap(
        sales_split,
        annot=True,
        fmt=".2f",
        cmap="YlGnBu"
    )

    plt.title(
        "Revenue by Customer Segment"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "sales_by_segment.png"
        )
    )

    plt.close()


    customer_counts = (
        merged_df
        .groupby(
            [
                "LIFESTAGE",
                "PREMIUM_CUSTOMER"
            ]
        )["LYLTY_CARD_NBR"]
        .nunique()
        .unstack()
        .fillna(0)
    )


    plt.figure(figsize=(12, 6))

    sns.heatmap(
        customer_counts,
        annot=True,
        fmt=".0f",
        cmap="Purples"
    )

    plt.title(
        "Customer Count by Segment"
    )

    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            "customer_counts_by_segment.png"
        )
    )

    plt.close()


    total_units = (
        merged_df
        .groupby(
            [
                "LIFESTAGE",
                "PREMIUM_CUSTOMER"
            ]
        )["PROD_QTY"]
        .sum()
    )

    unique_customers = (
        merged_df
        .groupby(
            [
                "LIFESTAGE",
                "PREMIUM_CUSTOMER"
            ]
        )["LYLTY_CARD_NBR"]
        .nunique()
    )


    avg_units = (
        total_units /
        unique_customers
    ).unstack().fillna(0)


    print(
        "\nAverage Units Per Customer:"
    )

    print(avg_units)


    merged_df["UNIT_PRICE"] = (
        merged_df["TOT_SALES"] /
        merged_df["PROD_QTY"]
    )


    avg_price = (
        merged_df
        .groupby(
            [
                "LIFESTAGE",
                "PREMIUM_CUSTOMER"
            ]
        )["UNIT_PRICE"]
        .mean()
        .unstack()
        .fillna(0)
    )


    print(
        "\nAverage Price Per Unit:"
    )

    print(avg_price)


    target_group = merged_df[
        merged_df["LIFESTAGE"].isin(
            [
                "YOUNG SINGLES/COUPLES",
                "MIDAGE SINGLES/COUPLES"
            ]
        )
    ]


    mainstream = target_group[
        target_group["PREMIUM_CUSTOMER"] == "Mainstream"
    ]["UNIT_PRICE"]


    other = target_group[
        target_group["PREMIUM_CUSTOMER"].isin(
            [
                "Budget",
                "Premium"
            ]
        )
    ]["UNIT_PRICE"]


    if len(mainstream) > 0 and len(other) > 0:

        t_stat, p_val = stats.ttest_ind(
            mainstream,
            other,
            equal_var=False
        )

        print(
            "\nT-test Mainstream vs Others:"
        )

        print(
            f"t-statistic: {t_stat:.4f}"
        )

        print(
            f"p-value: {p_val:.4e}"
        )

    else:
        print(
            "Not enough data for t-test."
        )


def perform_affinity_analysis(
        merged_df,
        target_lifestage,
        target_premium
):

    print(
        f"\n--- Affinity Analysis: {target_lifestage} "
        f"({target_premium}) ---"
    )


    target_segment = merged_df[
        (
            merged_df["LIFESTAGE"]
            == target_lifestage
        )
        &
        (
            merged_df["PREMIUM_CUSTOMER"]
            == target_premium
        )
    ]


    other_segments = merged_df[
        ~(
            (
                merged_df["LIFESTAGE"]
                == target_lifestage
            )
            &
            (
                merged_df["PREMIUM_CUSTOMER"]
                == target_premium
            )
        )
    ]


    target_brands = (
        target_segment
        .groupby("BRAND")["PROD_QTY"]
        .sum()
        /
        target_segment["PROD_QTY"].sum()
    )


    other_brands = (
        other_segments
        .groupby("BRAND")["PROD_QTY"]
        .sum()
        /
        other_segments["PROD_QTY"].sum()
    )


    brand_affinity = (
        target_brands
        .div(other_brands)
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .dropna()
        .reset_index(name="AFFINITY_INDEX")
    )


    print(
        "\nTop Brand Preferences:"
    )

    print(
        brand_affinity
        .sort_values(
            "AFFINITY_INDEX",
            ascending=False
        )
        .head(5)
    )


    target_sizes = (
        target_segment
        .groupby("PACK_SIZE")["PROD_QTY"]
        .sum()
        /
        target_segment["PROD_QTY"].sum()
    )


    other_sizes = (
        other_segments
        .groupby("PACK_SIZE")["PROD_QTY"]
        .sum()
        /
        other_segments["PROD_QTY"].sum()
    )


    size_affinity = (
        target_sizes
        .div(other_sizes)
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .dropna()
        .reset_index(name="AFFINITY_INDEX")
    )


    print(
        "\nTop Pack Sizes:"
    )

    print(
        size_affinity
        .sort_values(
            "AFFINITY_INDEX",
            ascending=False
        )
        .head(3)
    )


def main():

    output_dir = "visualizations"

    os.makedirs(
        output_dir,
        exist_ok=True
    )


    tx_path = "QVI_transaction_data.xlsx"
    cust_path = "QVI_purchase_behaviour.csv"


    if not os.path.exists(tx_path):
        raise FileNotFoundError(tx_path)

    if not os.path.exists(cust_path):
        raise FileNotFoundError(cust_path)


    tx_clean = load_and_clean_transactions(
        tx_path
    )


    check_missing_dates(
        tx_clean,
        output_dir
    )


    cust_clean = load_and_clean_customers(
        cust_path
    )


    merged_data = pd.merge(
        tx_clean,
        cust_clean,
        on="LYLTY_CARD_NBR",
        how="left"
    )


    assert len(merged_data) == len(tx_clean)


    merged_data.to_csv(
        "QVI_clean_data.csv",
        index=False
    )


    print(
        "\nClean dataset saved."
    )


    perform_segment_analysis(
        merged_data,
        output_dir
    )


    perform_affinity_analysis(
        merged_data,
        "YOUNG SINGLES/COUPLES",
        "Mainstream"
    )


if __name__ == "__main__":
    main()
