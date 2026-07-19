#!/usr/bin/env python3
"""
Quantium Virtual Internship - Retail Strategy and Analytics - Task 2

Finds control stores for trial stores and evaluates performance changes.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr


sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)


def load_and_preprocess_metrics(filepath):
    print("--- Loading Task 1 Clean Dataset ---")

    df = pd.read_csv(filepath)

    # Create monthly identifier
    df["DATE"] = pd.to_datetime(df["DATE"])
    df["YEARMONTH"] = (
        df["DATE"].dt.year * 100
        + df["DATE"].dt.month
    )

    # Aggregate store metrics
    metrics = (
        df.groupby(["STORE_NBR", "YEARMONTH"])
        .agg(
            totSales=("TOT_SALES", "sum"),
            nCustomers=("LYLTY_CARD_NBR", "nunique"),
            nTransactions=("TXN_ID", "nunique"),
            totalChips=("PROD_QTY", "sum"),
        )
        .reset_index()
    )

    # Create additional metrics
    metrics["nTxnPerCust"] = (
        metrics["nTransactions"]
        / metrics["nCustomers"]
    )

    metrics["nChipsPerTxn"] = (
        metrics["totalChips"]
        / metrics["nTransactions"]
    )

    metrics["avgPricePerUnit"] = (
        metrics["totSales"]
        / metrics["totalChips"]
    )

    return metrics.sort_values(
        ["STORE_NBR", "YEARMONTH"]
    ).reset_index(drop=True)


def calculate_correlation_table(metrics_df, trial_store, controls):
    """Calculate similarity correlations."""

    results = []

    trial = metrics_df[
        metrics_df["STORE_NBR"] == trial_store
    ]

    for control in controls:

        control_data = metrics_df[
            metrics_df["STORE_NBR"] == control
        ]

        merged = pd.merge(
            trial,
            control_data,
            on="YEARMONTH",
            suffixes=("_trial", "_control"),
        )

        if len(merged) < 2:
            continue

        sales_corr = 0
        customer_corr = 0

        if merged["totSales_trial"].nunique() > 1:
            sales_corr = pearsonr(
                merged["totSales_trial"],
                merged["totSales_control"],
            )[0]

        if merged["nCustomers_trial"].nunique() > 1:
            customer_corr = pearsonr(
                merged["nCustomers_trial"],
                merged["nCustomers_control"],
            )[0]

        results.append(
            {
                "Store1": trial_store,
                "Store2": control,
                "corr_sales": sales_corr,
                "corr_custs": customer_corr,
            }
        )

    return pd.DataFrame(results)


def calculate_magnitude_distance_table(metrics_df, trial_store, controls):
    """Calculate magnitude similarity scores."""

    distances = []

    trial = metrics_df[
        metrics_df["STORE_NBR"] == trial_store
    ]

    for control in controls:

        control_data = metrics_df[
            metrics_df["STORE_NBR"] == control
        ]

        merged = pd.merge(
            trial,
            control_data,
            on="YEARMONTH",
            suffixes=("_trial", "_control"),
        )

        for _, row in merged.iterrows():

            distances.append(
                {
                    "Store1": trial_store,
                    "Store2": control,
                    "YEARMONTH": row["YEARMONTH"],
                    "diff_sales": abs(
                        row["totSales_trial"]
                        - row["totSales_control"]
                    ),
                    "diff_custs": abs(
                        row["nCustomers_trial"]
                        - row["nCustomers_control"]
                    ),
                }
            )

    distance_df = pd.DataFrame(distances)

    if distance_df.empty:
        return pd.DataFrame()

    normalized = []

    for _, group in distance_df.groupby("YEARMONTH"):

        group = group.copy()

        for column, output in [
            ("diff_sales", "mag_sales"),
            ("diff_custs", "mag_custs"),
        ]:

            min_value = group[column].min()
            max_value = group[column].max()

            group[output] = 1 - (
                (group[column] - min_value)
                / (max_value - min_value + 1e-9)
            )

        normalized.append(group)

    return (
        pd.concat(normalized)
        .groupby(["Store1", "Store2"])
        .agg(
            mag_sales=("mag_sales", "mean"),
            mag_custs=("mag_custs", "mean"),
        )
        .reset_index()
    )


def select_control_store(metrics_df, trial_store, controls):
    """Select best matching control store."""

    corr = calculate_correlation_table(
        metrics_df,
        trial_store,
        controls,
    )

    distance = calculate_magnitude_distance_table(
        metrics_df,
        trial_store,
        controls,
    )

    scores = pd.merge(
        corr,
        distance,
        on=["Store1", "Store2"],
    )

    scores["sales_score"] = (
        scores["corr_sales"] * 0.5
        + scores["mag_sales"] * 0.5
    )

    scores["customer_score"] = (
        scores["corr_custs"] * 0.5
        + scores["mag_custs"] * 0.5
    )

    scores["control_score"] = (
        scores["sales_score"] * 0.5
        + scores["customer_score"] * 0.5
    )

    return int(
        scores.sort_values(
            "control_score",
            ascending=False,
        ).iloc[0]["Store2"]
    )


def evaluate_trial_uplift(
    metrics_df,
    trial_store,
    control_store,
    metric,
    label,
    output_dir,
):
    """Compare trial store with scaled control."""

    trial = metrics_df[
        metrics_df["STORE_NBR"] == trial_store
    ]

    control = metrics_df[
        metrics_df["STORE_NBR"] == control_store
    ].copy()

    trial_base = trial[
        trial["YEARMONTH"] < 201902
    ][metric].sum()

    control_base = control[
        control["YEARMONTH"] < 201902
    ][metric].sum()

    scaling_factor = (
        trial_base / control_base
        if control_base != 0
        else 1
    )

    control["scaled_control"] = (
        control[metric] * scaling_factor
    )

    comparison = pd.merge(
        trial[["YEARMONTH", metric]],
        control[["YEARMONTH", "scaled_control"]],
        on="YEARMONTH",
    )

    comparison["percentageDiff"] = (
        comparison[metric]
        - comparison["scaled_control"]
    ) / comparison["scaled_control"]

    baseline = comparison[
        comparison["YEARMONTH"] < 201902
    ]["percentageDiff"]

    std_dev = np.std(
        baseline,
        ddof=1,
    )

    results = comparison[
        comparison["YEARMONTH"].isin(
            [201902, 201903, 201904]
        )
    ].copy()

    results["t_value"] = (
        results["percentageDiff"]
        / std_dev
        if std_dev != 0
        else 0
    )

    print(f"\n--- Store {trial_store}: {metric} ---")
    print(results)

    comparison["Month_Date"] = pd.to_datetime(
        comparison["YEARMONTH"].astype(str),
        format="%Y%m",
    )

    plt.figure(figsize=(11, 5))

    plt.plot(
        comparison["Month_Date"],
        comparison[metric],
        marker="o",
        label=f"Trial Store {trial_store}",
    )

    plt.plot(
        comparison["Month_Date"],
        comparison["scaled_control"],
        marker="x",
        linestyle="--",
        label=f"Control Store {control_store}",
    )

    plt.plot(
        comparison["Month_Date"],
        comparison["scaled_control"] * (1 + std_dev * 2),
        linestyle=":",
        label="95% Confidence Bound",
    )

    plt.plot(
        comparison["Month_Date"],
        comparison["scaled_control"] * (1 - std_dev * 2),
        linestyle=":",
        label="5% Confidence Bound",
    )

    plt.axvspan(
        pd.Timestamp("2019-02-01"),
        pd.Timestamp("2019-04-01"),
        alpha=0.15,
        label="Trial Period",
    )

    plt.title(
        f"Store {trial_store} vs Control Store {control_store}"
    )
    plt.xlabel("Month")
    plt.ylabel(label)
    plt.legend()
    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        os.path.join(
            output_dir,
            f"trial_assessment_{trial_store}_{metric}.png",
        ),
        dpi=150,
    )

    plt.close()


def main():

    output_dir = "reports/figures"
    os.makedirs(output_dir, exist_ok=True)

    data_path = "QVI_data.csv"

    if not os.path.exists(data_path):
        print(f"Missing file: {data_path}")
        return

    metrics = load_and_preprocess_metrics(data_path)

    store_counts = metrics.groupby("STORE_NBR").size()

    complete_stores = store_counts[
        store_counts == 12
    ].index.tolist()

    trial_stores = [77, 86, 88]

    controls = [
        store
        for store in complete_stores
        if store not in trial_stores
    ]

    pre_trial = metrics[
        metrics["YEARMONTH"] < 201902
    ]

    for store in trial_stores:

        print("=" * 60)
        print(f"Processing Store {store}")

        control = select_control_store(
            pre_trial,
            store,
            controls,
        )

        print(
            f"Selected Control Store: {control}"
        )

        evaluate_trial_uplift(
            metrics,
            store,
            control,
            "totSales",
            "Total Sales",
            output_dir,
        )

        evaluate_trial_uplift(
            metrics,
            store,
            control,
            "nCustomers",
            "Customer Count",
            output_dir,
        )


if __name__ == "__main__":
    main()
