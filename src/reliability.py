from pathlib import Path
import matplotlib.pyplot as plt

import pandas as pd

# ==========================================
# 1. LOAD DATA
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "maintenance_log.csv"


def load_data():
    """Load historical maintenance records."""

    df = pd.read_csv(DATA_PATH)

    # Convert timestamp columns
    datetime_columns = [
        "Failure_Start",
        "Repair_Start",
        "Repair_End",
    ]

    for column in datetime_columns:
        df[column] = pd.to_datetime(df[column])

    return df


# ==========================================
# 2. BASIC DATA CHECK
# ==========================================

def check_data(df):
    """Print basic information about the maintenance dataset."""

    print("\n===== DATASET INFORMATION =====")
    print(f"Number of records : {len(df)}")
    print(f"Number of machines: {df['Machine_ID'].nunique()}")

    print("\nDate range:")
    print(f"From: {df['Failure_Start'].min()}")
    print(f"To  : {df['Failure_Start'].max()}")

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nDuplicate Event IDs:")
    print(df["Event_ID"].duplicated().sum())


# ==========================================
# 3. MTBF
# ==========================================

def calculate_mtbf(df):
    """
    Calculate Mean Time Between Failures.

    Operating_Hours represents operating time
    since the previous failure.
    """

    mtbf = (
        df.groupby("Machine_ID")["Operating_Hours"]
        .mean()
        .reset_index()
    )

    mtbf.rename(
        columns={"Operating_Hours": "MTBF_Hours"},
        inplace=True,
    )

    return mtbf


# ==========================================
# 4. MTTR
# ==========================================

def calculate_mttr(df):
    """Calculate Mean Time To Repair in hours."""

    mttr = (
        df.groupby("Machine_ID")["Repair_Time_Min"]
        .mean()
        .div(60)
        .reset_index()
    )

    mttr.rename(
        columns={"Repair_Time_Min": "MTTR_Hours"},
        inplace=True,
    )

    return mttr


# ==========================================
# 5. AVAILABILITY
# ==========================================

def calculate_availability(df):
    """
    Calculate intrinsic availability:

    Availability = MTBF / (MTBF + MTTR)
    """

    mtbf = calculate_mtbf(df)
    mttr = calculate_mttr(df)

    result = mtbf.merge(
        mttr,
        on="Machine_ID",
    )

    result["Availability"] = (
        result["MTBF_Hours"]
        / (result["MTBF_Hours"] + result["MTTR_Hours"])
    )

    result["Availability_Pct"] = (
        result["Availability"] * 100
    )

    return result


# ==========================================
# 6. FAILURE SUMMARY
# ==========================================

def failure_summary(df):
    """Summarize failures by machine."""

    summary = (
        df.groupby("Machine_ID")
        .agg(
            Failure_Count=("Event_ID", "count"),
            Total_Downtime_Min=("Downtime_Min", "sum"),
            Production_Loss=("Production_Loss_Qty", "sum"),
        )
        .reset_index()
    )

    summary["Total_Downtime_Hours"] = (
        summary["Total_Downtime_Min"] / 60
    )

    return summary


# ==========================================
# 7. FAILURE CATEGORY PARETO
# ==========================================

def failure_category_summary(df):
    """Summarize frequency and downtime by failure category."""

    summary = (
        df.groupby("Failure_Category")
        .agg(
            Failure_Count=("Event_ID", "count"),
            Downtime_Min=("Downtime_Min", "sum"),
        )
        .reset_index()
    )

    summary["Downtime_Hours"] = (
        summary["Downtime_Min"] / 60
    )

    summary = summary.sort_values(
        "Failure_Count",
        ascending=False,
    )

    return summary


# ==========================================
# 8. RUN SCRIPT
# ==========================================

if __name__ == "__main__":

    df = load_data()

    check_data(df)

    print("\n===== MTBF =====")
    print(calculate_mtbf(df).round(2))

    print("\n===== MTTR =====")
    print(calculate_mttr(df).round(2))

    print("\n===== AVAILABILITY =====")
    print(
        calculate_availability(df)[
            [
                "Machine_ID",
                "MTBF_Hours",
                "MTTR_Hours",
                "Availability_Pct",
            ]
        ].round(2)
    )

    print("\n===== MACHINE FAILURE SUMMARY =====")
    print(failure_summary(df).round(2))

    print("\n===== FAILURE CATEGORY =====")
    print(failure_category_summary(df).round(2))

# ==========================================
# 8. RELIABILITY SUMMARY
# ==========================================

def reliability_summary(df):
    """
    Create one consolidated reliability table
    for all machines.
    """

    availability = calculate_availability(df)
    failures = failure_summary(df)

    summary = availability.merge(
        failures,
        on="Machine_ID",
        how="left",
    )

    columns = [
        "Machine_ID",
        "Failure_Count",
        "MTBF_Hours",
        "MTTR_Hours",
        "Availability_Pct",
        "Total_Downtime_Hours",
        "Production_Loss",
    ]

    return summary[columns]


# ==========================================
# 9. MTBF CHART
# ==========================================

def plot_mtbf(df):
    """Plot MTBF by machine."""

    mtbf = calculate_mtbf(df)

    mtbf = mtbf.sort_values(
        "MTBF_Hours",
        ascending=False,
    )

    plt.figure(figsize=(10, 5))

    plt.bar(
        mtbf["Machine_ID"],
        mtbf["MTBF_Hours"],
    )

    plt.title("MTBF by Machine")
    plt.xlabel("Machine")
    plt.ylabel("MTBF (Operating Hours)")
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()


# ==========================================
# 10. DOWNTIME CHART
# ==========================================

def plot_downtime(df):
    """Plot total downtime by machine."""

    summary = failure_summary(df)

    summary = summary.sort_values(
        "Total_Downtime_Hours",
        ascending=False,
    )

    plt.figure(figsize=(10, 5))

    plt.bar(
        summary["Machine_ID"],
        summary["Total_Downtime_Hours"],
    )

    plt.title("Total Downtime by Machine")
    plt.xlabel("Machine")
    plt.ylabel("Downtime (Hours)")
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()


# ==========================================
# 11. FAILURE CATEGORY PARETO
# ==========================================

def plot_failure_pareto(df):
    """
    Create Pareto chart of failure categories.

    Bars = failure count
    Line = cumulative percentage
    """

    pareto = failure_category_summary(df)

    pareto = pareto.sort_values(
        "Failure_Count",
        ascending=False,
    ).copy()

    pareto["Cumulative_Pct"] = (
        pareto["Failure_Count"].cumsum()
        / pareto["Failure_Count"].sum()
        * 100
    )

    fig, ax1 = plt.subplots(figsize=(10, 5))

    # Failure count
    ax1.bar(
        pareto["Failure_Category"],
        pareto["Failure_Count"],
    )

    ax1.set_xlabel("Failure Category")
    ax1.set_ylabel("Failure Count")
    ax1.tick_params(axis="x", rotation=45)

    # Cumulative percentage
    ax2 = ax1.twinx()

    ax2.plot(
        pareto["Failure_Category"],
        pareto["Cumulative_Pct"],
        marker="o",
    )

    ax2.set_ylabel("Cumulative Percentage (%)")
    ax2.set_ylim(0, 110)

    ax2.axhline(
        80,
        linestyle="--",
    )

    plt.title("Failure Category Pareto")

    fig.tight_layout()
    plt.show()

# ==========================================
# 12. RUN SCRIPT
# ==========================================

if __name__ == "__main__":

    df = load_data()

    # --------------------------
    # Data check
    # --------------------------

    check_data(df)

    # --------------------------
    # Reliability summary
    # --------------------------

    summary = reliability_summary(df)

    print("\n===== RELIABILITY SUMMARY =====")

    print(
        summary.round(
            {
                "MTBF_Hours": 2,
                "MTTR_Hours": 2,
                "Availability_Pct": 2,
                "Total_Downtime_Hours": 2,
            }
        ).to_string(index=False)
    )

    # --------------------------
    # Charts
    # --------------------------

    plot_mtbf(df)

    plot_downtime(df)

    plot_failure_pareto(df)
