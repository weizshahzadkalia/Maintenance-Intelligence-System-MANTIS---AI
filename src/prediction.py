from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats


# ==========================================
# 1. LOAD DATA
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "maintenance_log.csv"


def load_data():
    """Load maintenance history."""

    df = pd.read_csv(DATA_PATH)

    df["Failure_Start"] = pd.to_datetime(
        df["Failure_Start"]
    )

    return df


# ==========================================
# 2. GET TBF DATA
# ==========================================

def get_tbf(df, machine_id):
    """
    Get Time Between Failure observations
    for one machine.

    Operating_Hours represents operating
    hours since previous failure.
    """

    data = df.loc[
        df["Machine_ID"] == machine_id,
        "Operating_Hours"
    ].dropna()

    return data.to_numpy()

def get_downtime(df, machine_id):
    """
    Get historical downtime observations
    for one machine in hours.
    """

    downtime = df.loc[
        df["Machine_ID"] == machine_id,
        "Downtime_Min"
    ].dropna()

    return (
        downtime.to_numpy()
        / 60
    )

def get_ttr(df, machine_id):
    """
    Get historical repair time observations
    for one machine in hours.
    """

    repair_time = df.loc[
        df["Machine_ID"] == machine_id,
        "Repair_Time_Min"
    ].dropna()

    return repair_time.to_numpy() / 60

# ==========================================
# 3. DISTRIBUTIONS
# ==========================================

DISTRIBUTIONS = {
    "Exponential": stats.expon,
    "Weibull": stats.weibull_min,
    "Lognormal": stats.lognorm,
    "Gamma": stats.gamma,
}


# ==========================================
# 4. FIT DISTRIBUTIONS
# ==========================================

def fit_distributions(tbf):
    """
    Fit candidate probability distributions
    to TBF observations.

    Candidate distributions:
    - Exponential
    - Weibull
    - Lognormal
    - Gamma

    Model selection:
    - AIC
    - KS goodness-of-fit test
    """

    results = []

    for name, distribution in DISTRIBUTIONS.items():

        # ----------------------------------
        # Fit distribution
        # ----------------------------------

        params = distribution.fit(
            tbf,
            floc=0,
        )

        # ----------------------------------
        # Log likelihood
        # ----------------------------------

        log_likelihood = np.sum(
            distribution.logpdf(
                tbf,
                *params,
            )
        )

        # Number of free parameters.
        # loc is fixed at zero, so it is
        # not counted as an estimated parameter.
        k = len(params) - 1

        # ----------------------------------
        # AIC
        # ----------------------------------

        aic = (
            2 * k
            - 2 * log_likelihood
        )

        # ----------------------------------
        # Kolmogorov-Smirnov test
        # ----------------------------------

        ks_statistic, ks_pvalue = (
            stats.kstest(
                tbf,
                distribution.cdf,
                args=params,
            )
        )

        results.append(
            {
                "Distribution": name,
                "AIC": aic,
                "KS_Statistic": ks_statistic,
                "KS_PValue": ks_pvalue,
                "Parameters": params,
            }
        )

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(
        "AIC"
    ).reset_index(drop=True)

    return results_df

def fit_all_machines(df, value_getter):
    """
    Fit all candidate distributions for every machine.

    value_getter determines which variable is modeled,
    for example:
        get_tbf
        get_downtime

    Returns:
        all_results
        best_models
    """

    all_results = []
    best_models = {}

    machines = sorted(
        df["Machine_ID"].unique()
    )

    for machine_id in machines:

        data = value_getter(
            df,
            machine_id,
        )

        results = fit_distributions(
            data
        )

        # Store all fitted distributions
        machine_results = results.copy()

        machine_results.insert(
            0,
            "Machine_ID",
            machine_id,
        )

        machine_results.insert(
            1,
            "Observations",
            len(data),
        )

        all_results.append(
            machine_results
        )

        # Best model = lowest AIC
        best = results.iloc[0]

        best_models[machine_id] = {
            "Distribution":
                best["Distribution"],

            "AIC":
                best["AIC"],

            "KS_Statistic":
                best["KS_Statistic"],

            "KS_PValue":
                best["KS_PValue"],

            "Parameters":
                best["Parameters"],
        }

    all_results = pd.concat(
        all_results,
        ignore_index=True,
    )

    return (
        all_results,
        best_models,
    )

def create_best_model_summary(
    df,
    best_models,
    value_getter,
    mean_column_name,
):
    """
    Create summary table for selected
    machine probability models.
    """

    records = []

    for machine_id, model in best_models.items():

        data = value_getter(
            df,
            machine_id,
        )

        records.append(
            {
                "Machine_ID":
                    machine_id,

                "Observations":
                    len(data),

                mean_column_name:
                    np.mean(data),

                "Best_Distribution":
                    model["Distribution"],

                "AIC":
                    model["AIC"],

                "KS_Statistic":
                    model["KS_Statistic"],

                "KS_PValue":
                    model["KS_PValue"],

                "Parameters":
                    model["Parameters"],
            }
        )

    return pd.DataFrame(
        records
    )

def get_distribution_model(model_info):
    """
    Convert stored model information into
    a SciPy distribution object and parameters.
    """

    distribution_name = model_info["Distribution"]
    params = model_info["Parameters"]

    distribution = DISTRIBUTIONS[distribution_name]

    return distribution, params

def simulate_machine(
    machine_id,
    tbf_models,
    ttr_models,
    downtime_models,
    forecast_hours,
    simulations=10000,
    random_seed=42,
):
    """
    Monte Carlo simulation for one machine.

    Simulates:
    - Number of failures
    - Total downtime
    - Mean TBF / MTBF
    - Mean TTR / MTTR

    over the specified future operating horizon.
    """

    rng = np.random.default_rng(
        random_seed
    )

    # ======================================
    # LOAD PROBABILITY MODELS
    # ======================================

    # TBF model

    tbf_distribution, tbf_params = (
        get_distribution_model(
            tbf_models[machine_id]
        )
    )

    # TTR model

    ttr_distribution, ttr_params = (
        get_distribution_model(
            ttr_models[machine_id]
        )
    )

    # Downtime model

    downtime_distribution, downtime_params = (
        get_distribution_model(
            downtime_models[machine_id]
        )
    )

    # ======================================
    # SIMULATION STORAGE
    # ======================================

    failure_counts = np.zeros(
        simulations,
        dtype=int
    )

    downtime_totals = np.zeros(
        simulations
    )

    # NaN is intentional.
    # A simulation with no failure has no
    # observed MTBF / MTTR.

    tbf_means = np.full(
        simulations,
        np.nan
    )

    ttr_means = np.full(
        simulations,
        np.nan
    )

    # ======================================
    # MONTE CARLO
    # ======================================

    for simulation in range(
        simulations
    ):

        operating_time = 0.0
        failures = 0
        downtime = 0.0

        # Store all failures occurring
        # during THIS simulation.

        tbf_history = []
        ttr_history = []

        while True:

            # ----------------------------------
            # SAMPLE NEXT FAILURE
            # ----------------------------------

            next_tbf = (
                tbf_distribution.rvs(
                    *tbf_params,
                    random_state=rng
                )
            )

            # Failure occurs beyond forecast
            # horizon -> simulation finished.

            if (
                operating_time + next_tbf
                > forecast_hours
            ):
                break

            # Failure occurs inside horizon

            operating_time += next_tbf

            failures += 1

            tbf_history.append(
                next_tbf
            )

            # ----------------------------------
            # SAMPLE REPAIR TIME
            # ----------------------------------

            repair_time = (
                ttr_distribution.rvs(
                    *ttr_params,
                    random_state=rng
                )
            )

            ttr_history.append(
                repair_time
            )

            # ----------------------------------
            # SAMPLE DOWNTIME
            # ----------------------------------

            failure_downtime = (
                downtime_distribution.rvs(
                    *downtime_params,
                    random_state=rng
                )
            )

            downtime += (
                failure_downtime
            )

        # ======================================
        # STORE SIMULATION RESULT
        # ======================================

        failure_counts[
            simulation
        ] = failures

        downtime_totals[
            simulation
        ] = downtime

        if tbf_history:

            tbf_means[
                simulation
            ] = np.mean(
                tbf_history
            )

        if ttr_history:

            ttr_means[
                simulation
            ] = np.mean(
                ttr_history
            )

    return (
        failure_counts,
        downtime_totals,
        tbf_means,
        ttr_means
    )

def summarize_simulation(
    machine_id,
    failure_counts,
    downtime_totals,
    tbf_means,
    ttr_means,
):
    """
    Summarize Monte Carlo simulation results
    for one machine.
    """

    # ======================================
    # REMOVE SIMULATIONS WITHOUT FAILURES
    # ======================================

    valid_tbf = tbf_means[
        ~np.isnan(tbf_means)
    ]

    valid_ttr = ttr_means[
        ~np.isnan(ttr_means)
    ]

    # ======================================
    # MTBF SUMMARY
    # ======================================

    if len(valid_tbf) > 0:

        expected_mtbf = np.mean(
            valid_tbf
        )

        mtbf_p05 = np.percentile(
            valid_tbf,
            5
        )

        mtbf_p10 = np.percentile(
            valid_tbf,
            10
        )

        mtbf_p50 = np.percentile(
            valid_tbf,
            50
        )

    else:

        expected_mtbf = np.nan
        mtbf_p05 = np.nan
        mtbf_p10 = np.nan
        mtbf_p50 = np.nan

    # ======================================
    # MTTR SUMMARY
    # ======================================

    if len(valid_ttr) > 0:

        expected_mttr = np.mean(
            valid_ttr
        )

        mttr_p50 = np.percentile(
            valid_ttr,
            50
        )

        mttr_p90 = np.percentile(
            valid_ttr,
            90
        )

        mttr_p95 = np.percentile(
            valid_ttr,
            95
        )

    else:

        expected_mttr = np.nan
        mttr_p50 = np.nan
        mttr_p90 = np.nan
        mttr_p95 = np.nan

    # ======================================
    # RETURN SUMMARY
    # ======================================

    return {

        "Machine_ID":
            machine_id,

        # ----------------------------------
        # FAILURE
        # ----------------------------------

        "Expected_Failures":
            np.mean(
                failure_counts
            ),

        "Probability_At_Least_One_Failure":
            np.mean(
                failure_counts >= 1
            ) * 100,

        # ----------------------------------
        # DOWNTIME
        # ----------------------------------

        "Expected_Downtime_Hours":
            np.mean(
                downtime_totals
            ),

        "Downtime_P50_Hours":
            np.percentile(
                downtime_totals,
                50
            ),

        "Downtime_P90_Hours":
            np.percentile(
                downtime_totals,
                90
            ),

        "Downtime_P95_Hours":
            np.percentile(
                downtime_totals,
                95
            ),

        # ----------------------------------
        # MTBF
        # ----------------------------------

        "Expected_MTBF_Hours":
            expected_mtbf,

        "MTBF_P05_Hours":
            mtbf_p05,

        "MTBF_P10_Hours":
            mtbf_p10,

        "MTBF_P50_Hours":
            mtbf_p50,

        # ----------------------------------
        # MTTR
        # ----------------------------------

        "Expected_MTTR_Hours":
            expected_mttr,

        "MTTR_P50_Hours":
            mttr_p50,

        "MTTR_P90_Hours":
            mttr_p90,

        "MTTR_P95_Hours":
            mttr_p95,
    }

def simulate_all_machines(
    df,
    tbf_models,
    ttr_models,
    downtime_models,
    forecast_hours,
    simulations=10000,
):
    """
    Run Monte Carlo forecast for every machine.

    Returns
    -------
    summary_df:
        One summary row per machine.

    simulation_df:
        Individual Monte Carlo simulation
        results for further analysis and
        visualization.
    """

    results = []

    simulation_results = []

    machines = sorted(
        df["Machine_ID"]
        .dropna()
        .unique()
    )

    # ======================================
    # RUN EACH MACHINE
    # ======================================

    for index, machine_id in enumerate(
        machines
    ):

        (
            failure_counts,
            downtime_totals,
            tbf_means,
            ttr_means

        ) = simulate_machine(

            machine_id,
            tbf_models,
            ttr_models,
            downtime_models,
            forecast_hours,

            simulations=simulations,

            random_seed=42 + index,
        )

        # ==================================
        # SUMMARY
        # ==================================

        summary = (
            summarize_simulation(

                machine_id,

                failure_counts,

                downtime_totals,

                tbf_means,

                ttr_means,
            )
        )

        results.append(
            summary
        )

        # ==================================
        # INDIVIDUAL SIMULATION RESULTS
        # ==================================

        machine_simulations = (
            pd.DataFrame(
                {
                    "Machine_ID":
                        machine_id,

                    "Simulation":
                        np.arange(
                            1,
                            simulations + 1
                        ),

                    "Failure_Count":
                        failure_counts,

                    "Downtime_Hours":
                        downtime_totals,

                    "MTBF_Hours":
                        tbf_means,

                    "MTTR_Hours":
                        ttr_means,
                }
            )
        )

        simulation_results.append(
            machine_simulations
        )

    # ======================================
    # COMBINE RESULTS
    # ======================================

    summary_df = pd.DataFrame(
        results
    )

    simulation_df = pd.concat(
        simulation_results,
        ignore_index=True
    )

    return (
        summary_df,
        simulation_df
    )

# ==========================================
# 5. FAILURE PROBABILITY
# ==========================================

def failure_probability(
    distribution,
    params,
    current_age,
    future_hours,
):
    """
    Calculate conditional probability of failure.

    Example:
    Machine survived to 150 hours.
    What is probability it fails before 200 hours?
    """

    future_age = (
        current_age + future_hours
    )

    survival_now = distribution.sf(
        current_age,
        *params,
    )

    survival_future = distribution.sf(
        future_age,
        *params,
    )

    probability = (
        1
        - survival_future / survival_now
    )

    return probability


# ==========================================
# 6. PLOT DISTRIBUTION FIT
# ==========================================

def plot_distribution_fit(
    tbf,
    machine_id,
):
    """Compare fitted distributions visually."""

    x = np.linspace(
        0,
        max(tbf) * 1.1,
        500,
    )

    plt.figure(figsize=(10, 6))

    plt.hist(
        tbf,
        bins=20,
        density=True,
        alpha=0.4,
        label="Historical TBF",
    )

    results = fit_distributions(tbf)

    for _, row in results.iterrows():

        name = row["Distribution"]
        params = row["Parameters"]

        distribution = DISTRIBUTIONS[name]

        pdf = distribution.pdf(
            x,
            *params,
        )

        plt.plot(
            x,
            pdf,
            label=name,
        )

    plt.title(
        f"TBF Distribution Fit - {machine_id}"
    )

    plt.xlabel(
        "Time Between Failures (Operating Hours)"
    )

    plt.ylabel(
        "Probability Density"
    )

    plt.legend()

    plt.tight_layout()

    plt.show()

# ==========================================
# 7. RUN SCRIPT
# ==========================================

if __name__ == "__main__":

    df = load_data()

    # ======================================
    # TBF MODEL
    # ======================================

    tbf_results, tbf_models = (
        fit_all_machines(
            df,
            get_tbf,
        )
    )

    # Show all TBF distribution fits

    print(
        "\n===== ALL TBF DISTRIBUTION FITS ====="
    )

    print(
        tbf_results[
            [
                "Machine_ID",
                "Observations",
                "Distribution",
                "AIC",
                "KS_Statistic",
                "KS_PValue",
            ]
        ].round(
            {
                "AIC": 2,
                "KS_Statistic": 4,
                "KS_PValue": 4,
            }
        ).to_string(index=False)
    )

    # Best TBF model per machine

    tbf_summary = (
        create_best_model_summary(
            df,
            tbf_models,
            get_tbf,
            "Mean_TBF_Hours",
        )
    )

    print(
        "\n===== BEST TBF DISTRIBUTION ====="
    )

    print(
        tbf_summary[
            [
                "Machine_ID",
                "Observations",
                "Mean_TBF_Hours",
                "Best_Distribution",
                "AIC",
                "KS_Statistic",
                "KS_PValue",
            ]
        ].round(
            {
                "Mean_TBF_Hours": 2,
                "AIC": 2,
                "KS_Statistic": 4,
                "KS_PValue": 4,
            }
        ).to_string(index=False)
    )

    # ======================================
    # TTR MODEL
    # ======================================

    ttr_results, ttr_models = (
        fit_all_machines(
            df,
            get_ttr,
        )
    )

    print(
        "\n===== ALL TTR DISTRIBUTION FITS ====="
    )

    print(
        ttr_results[
            [
                "Machine_ID",
                "Observations",
                "Distribution",
                "AIC",
                "KS_Statistic",
                "KS_PValue",
            ]
        ].round(
            {
                "AIC": 2,
                "KS_Statistic": 4,
                "KS_PValue": 4,
            }
        ).to_string(
            index=False
        )
    )

    # ======================================
    # BEST TTR MODEL
    # ======================================

    ttr_summary = (
        create_best_model_summary(
            df,
            ttr_models,
            get_ttr,
            "Mean_TTR_Hours",
        )
    )

    print(
        "\n===== BEST TTR DISTRIBUTION ====="
    )

    print(
        ttr_summary[
            [
                "Machine_ID",
                "Observations",
                "Mean_TTR_Hours",
                "Best_Distribution",
                "AIC",
                "KS_Statistic",
                "KS_PValue",
            ]
        ].round(
            {
                "Mean_TTR_Hours": 2,
                "AIC": 2,
                "KS_Statistic": 4,
                "KS_PValue": 4,
            }
        ).to_string(
            index=False
        )
    )

    # ======================================
    # DOWNTIME MODEL
    # ======================================

    downtime_results, downtime_models = (
        fit_all_machines(
            df,
            get_downtime,
        )
    )

    # Show all downtime distribution fits

    print(
        "\n===== ALL DOWNTIME DISTRIBUTION FITS ====="
    )

    print(
        downtime_results[
            [
                "Machine_ID",
                "Observations",
                "Distribution",
                "AIC",
                "KS_Statistic",
                "KS_PValue",
            ]
        ].round(
            {
                "AIC": 2,
                "KS_Statistic": 4,
                "KS_PValue": 4,
            }
        ).to_string(index=False)
    )

    # Best downtime model per machine

    downtime_summary = (
        create_best_model_summary(
            df,
            downtime_models,
            get_downtime,
            "Mean_Downtime_Hours",
        )
    )

    print(
        "\n===== BEST DOWNTIME DISTRIBUTION ====="
    )

    print(
        downtime_summary[
            [
                "Machine_ID",
                "Observations",
                "Mean_Downtime_Hours",
                "Best_Distribution",
                "AIC",
                "KS_Statistic",
                "KS_PValue",
            ]
        ].round(
            {
                "Mean_Downtime_Hours": 2,
                "AIC": 2,
                "KS_Statistic": 4,
                "KS_PValue": 4,
            }
        ).to_string(index=False)
    )

    # ======================================
    # MONTE CARLO FORECAST
    # ======================================

    forecast_days = 30
    operating_hours_per_day = 22.5

    forecast_hours = (
        forecast_days
        * operating_hours_per_day
    )

    monte_carlo_summary, simulation_data = (
        simulate_all_machines(
            df,
            tbf_models,
            ttr_models,
            downtime_models,
            forecast_hours,
            simulations=10000,
        )
    )

    print(
        "\n===== MONTE CARLO 30-DAY FORECAST ====="
    )

    print(
        f"Forecast horizon: "
        f"{forecast_days} days "
        f"({forecast_hours:.0f} operating hours)"
    )

    print(
        monte_carlo_summary.round(
            {
                "Expected_Failures": 2,
                "Probability_At_Least_One_Failure": 2,

                "Expected_Downtime_Hours": 2,
                "Downtime_P50_Hours": 2,
                "Downtime_P90_Hours": 2,
                "Downtime_P95_Hours": 2,

                "Expected_MTBF_Hours": 2,
                "MTBF_P05_Hours": 2,
                "MTBF_P10_Hours": 2,
                "MTBF_P50_Hours": 2,

                "Expected_MTTR_Hours": 2,
                "MTTR_P50_Hours": 2,
                "MTTR_P90_Hours": 2,
                "MTTR_P95_Hours": 2,
            }
        ).to_string(index=False)
    )