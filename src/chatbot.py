import json
import re
import pandas as pd

from groq import Groq

# ==========================================
# MACHINE DETECTION
# ==========================================

def detect_machines(
    question,
    valid_machines,
):
    """
    Detect machine references from natural language.

    Examples:
        CNC-06
        CNC 06
        CNC06
        CNC 6
        machine 6
        machine 06
    """

    question_upper = question.upper()

    detected = []

    for machine in valid_machines:

        # Example:
        # CNC-06 -> 06 -> 6
        machine_number = str(
            int(
                machine.split("-")[-1]
            )
        )

        patterns = [
            # CNC-06
            rf"\b{re.escape(machine.upper())}\b",

            # CNC 6 / CNC 06 / CNC6 / CNC06
            rf"\bCNC[\s\-]?0*{machine_number}\b",

            # machine 6 / machine 06
            rf"\bMACHINE[\s\-]?0*{machine_number}\b",
        ]

        if any(
            re.search(
                pattern,
                question_upper,
            )
            for pattern in patterns
        ):
            detected.append(machine)

    return detected

# ==========================================
# MACHINE HISTORY PROFILE
# ==========================================

def get_data_period(df):
    """
    Return the historical period covered
    by the maintenance dataset.
    """

    start_date = pd.to_datetime(
        df["Failure_Start"]
    ).min()

    end_date = pd.to_datetime(
        df["Failure_Start"]
    ).max()

    period_days = (
        end_date - start_date
    ).days + 1

    return {
        "Start_Date":
            start_date.strftime("%d %b %Y"),

        "End_Date":
            end_date.strftime("%d %b %Y"),

        "Period_Days":
            period_days,
    }

def get_machine_history_profile(
    df,
    machine_id,
):
    """
    Build historical maintenance profile
    for one machine.
    """

    machine_df = df[
        df["Machine_ID"] == machine_id
    ].copy()

    if machine_df.empty:
        return None

    avg_downtime_hours = (
        machine_df["Downtime_Min"].mean()
        / 60
    )

    top_failure_category = (
        machine_df["Failure_Category"]
        .value_counts()
        .idxmax()
    )

    top_component = (
        machine_df["Component"]
        .value_counts()
        .idxmax()
    )

    top_failure_mode = (
        machine_df["Failure_Mode"]
        .value_counts()
        .idxmax()
    )

    return {
        "Machine_ID":
            machine_id,

        "Average_Downtime_Hours":
            round(float(avg_downtime_hours), 1),

        "Top_Failure_Category":
            top_failure_category,

        "Top_Component":
            top_component,

        "Top_Failure_Mode":
            top_failure_mode,
    }

def get_last_machine_from_history(
    conversation_history,
    valid_machines,
):
    """
    Find the most recently mentioned machine
    in conversation history.
    """

    if not conversation_history:
        return []

    for message in reversed(
        conversation_history
    ):

        detected = detect_machines(
            message["content"],
            valid_machines,
        )

        if detected:
            return detected

    return []

# ==========================================
# RELIABILITY PROFILE
# ==========================================

def get_reliability_profile(
    reliability,
    machine_id,
):

    machine_data = reliability[
        reliability["Machine_ID"]
        == machine_id
    ]

    if machine_data.empty:
        return None

    row = machine_data.iloc[0]

    return {
        "MTBF_Hours":
            round(float(row["MTBF_Hours"]), 1),

        "MTTR_Hours":
            round(float(row["MTTR_Hours"]), 1),

        "Availability_Pct":
            round(float(row["Availability_Pct"]), 1),

        "Failure_Count":
            int(row["Failure_Count"]),

        "Total_Downtime_Hours":
            round(float(row["Total_Downtime_Hours"]), 1),
    }

# ==========================================
# PREDICTION PROFILE
# ==========================================

def get_prediction_profile(
    prediction,
    machine_id,
):

    machine_data = prediction[
        prediction["Machine_ID"]
        == machine_id
    ]

    if machine_data.empty:
        return None

    row = machine_data.iloc[0]

    return {
        # ==================================
        # FAILURE
        # ==================================

        "Expected_Failures":
            round(
                float(
                    row["Expected_Failures"]
                ),
                1,
            ),

        "Failure_Probability_Pct":
            round(
                float(
                    row[
                        "Probability_At_Least_One_Failure"
                    ]
                ),
                1,
            ),

        # ==================================
        # DOWNTIME
        # ==================================

        "Expected_Downtime_Hours":
            round(
                float(
                    row[
                        "Expected_Downtime_Hours"
                    ]
                ),
                1,
            ),

        "P50_Downtime_Hours":
            round(
                float(
                    row[
                        "Downtime_P50_Hours"
                    ]
                ),
                1,
            ),

        "P90_Downtime_Hours":
            round(
                float(
                    row[
                        "Downtime_P90_Hours"
                    ]
                ),
                1,
            ),

        "P95_Downtime_Hours":
            round(
                float(
                    row[
                        "Downtime_P95_Hours"
                    ]
                ),
                1,
            ),

        # ==================================
        # MTBF
        # ==================================

        "Expected_MTBF_Hours":
            round(
                float(
                    row[
                        "Expected_MTBF_Hours"
                    ]
                ),
                1,
            ),

        "MTBF_P50_Hours":
            round(
                float(
                    row[
                        "MTBF_P50_Hours"
                    ]
                ),
                1,
            ),

        "MTBF_P10_Hours":
            round(
                float(
                    row[
                        "MTBF_P10_Hours"
                    ]
                ),
                1,
            ),

        "MTBF_P05_Hours":
            round(
                float(
                    row[
                        "MTBF_P05_Hours"
                    ]
                ),
                1,
            ),

        # ==================================
        # MTTR
        # ==================================

        "Expected_MTTR_Hours":
            round(
                float(
                    row[
                        "Expected_MTTR_Hours"
                    ]
                ),
                2,
            ),

        "MTTR_P50_Hours":
            round(
                float(
                    row[
                        "MTTR_P50_Hours"
                    ]
                ),
                2,
            ),

        "MTTR_P90_Hours":
            round(
                float(
                    row[
                        "MTTR_P90_Hours"
                    ]
                ),
                2,
            ),

        "MTTR_P95_Hours":
            round(
                float(
                    row[
                        "MTTR_P95_Hours"
                    ]
                ),
                2,
            ),
    }

# ==========================================
# FLEET PROFILE
# ==========================================

def get_fleet_profile(
    reliability,
    prediction,
):

    highest_downtime = (
        reliability
        .sort_values(
            "Total_Downtime_Hours",
            ascending=False,
        )
        .iloc[0]
    )

    lowest_mtbf = (
        reliability
        .sort_values(
            "MTBF_Hours",
            ascending=True,
        )
        .iloc[0]
    )

    lowest_availability = (
        reliability
        .sort_values(
            "Availability_Pct",
            ascending=True,
        )
        .iloc[0]
    )

    highest_predicted_downtime = (
        prediction
        .sort_values(
            "Expected_Downtime_Hours",
            ascending=False,
        )
        .iloc[0]
    )

    highest_p90 = (
        prediction
        .sort_values(
            "Downtime_P90_Hours",
            ascending=False,
        )
        .iloc[0]
    )

    return {
        "Highest_Historical_Downtime_Machine":
            highest_downtime["Machine_ID"],

        "Highest_Historical_Downtime_Hours":
            round(
                float(
                    highest_downtime[
                        "Total_Downtime_Hours"
                    ]
                ),
                1,
            ),

        "Lowest_MTBF_Machine":
            lowest_mtbf["Machine_ID"],

        "Lowest_MTBF_Hours":
            round(
                float(
                    lowest_mtbf["MTBF_Hours"]
                ),
                1,
            ),

        "Lowest_Availability_Machine":
            lowest_availability["Machine_ID"],

        "Lowest_Availability_Pct":
            round(
                float(
                    lowest_availability[
                        "Availability_Pct"
                    ]
                ),
                1,
            ),

        "Highest_Predicted_Downtime_Machine":
            highest_predicted_downtime[
                "Machine_ID"
            ],

        "Highest_Predicted_Downtime_Hours":
            round(
                float(
                    highest_predicted_downtime[
                        "Expected_Downtime_Hours"
                    ]
                ),
                1,
            ),

        "Highest_P90_Machine":
            highest_p90["Machine_ID"],

        "Highest_P90_Hours":
            round(
                float(
                    highest_p90[
                        "Downtime_P90_Hours"
                    ]
                ),
                1,
            ),
    }

# ==========================================
# MACHINE CONTEXT
# ==========================================

def get_all_machine_summary(
    df,
    reliability,
    prediction,
):
    """
    Build compact analytical summaries
    for every machine.

    Historical metrics are calculated from
    the provided dataframe, which may already
    be filtered to a requested time period.

    Reliability metrics remain based on the
    full historical reliability analysis.

    Prediction metrics represent the currently
    selected forecast horizon.
    """

    summaries = {}

    # Use reliability to establish the complete
    # machine list, even if a machine had zero
    # failures in the requested historical period.
    machines = sorted(
        reliability["Machine_ID"].unique()
    )

    for machine_id in machines:

        # ======================================
        # HISTORICAL DATA
        # ======================================

        machine_df = df[
            df["Machine_ID"] == machine_id
        ]

        historical_failures = len(
            machine_df
        )

        historical_downtime = (
            machine_df["Downtime_Min"].sum()
            / 60
            if not machine_df.empty
            else 0
        )

        summary = {
            "Historical_Failures":
                int(historical_failures),

            "Historical_Downtime_Hours":
                round(
                    float(historical_downtime),
                    1,
                ),
        }

        # ======================================
        # LONG-TERM RELIABILITY
        # ======================================

        reliability_row = reliability[
            reliability["Machine_ID"]
            == machine_id
        ]

        if not reliability_row.empty:

            r = reliability_row.iloc[0]

            summary.update({
                "MTBF_Hours":
                    round(
                        float(r["MTBF_Hours"]),
                        1,
                    ),

                "MTTR_Hours":
                    round(
                        float(r["MTTR_Hours"]),
                        1,
                    ),

                "Availability_Pct":
                    round(
                        float(
                            r["Availability_Pct"]
                        ),
                        1,
                    ),
            })

        # ======================================
        # FUTURE PREDICTION
        # ======================================

        prediction_row = prediction[
            prediction["Machine_ID"]
            == machine_id
        ]

        if not prediction_row.empty:

            p = prediction_row.iloc[0]

            summary.update({

                # ======================================
                # FAILURE PREDICTION
                # ======================================

                "Expected_Failures":
                    round(
                        float(
                            p["Expected_Failures"]
                        ),
                        1,
                    ),

                # ======================================
                # DOWNTIME PREDICTION
                # ======================================

                "Expected_Downtime_Hours":
                    round(
                        float(
                            p[
                                "Expected_Downtime_Hours"
                            ]
                        ),
                        1,
                    ),

                "Typical_Downtime_Hours":
                    round(
                        float(
                            p[
                                "Downtime_P50_Hours"
                            ]
                        ),
                        1,
                    ),

                "High_Risk_Downtime_Hours":
                    round(
                        float(
                            p[
                                "Downtime_P90_Hours"
                            ]
                        ),
                        1,
                    ),

                # ======================================
                # MTBF PREDICTION
                # ======================================

                "Expected_MTBF_Hours":
                    round(
                        float(
                            p[
                                "Expected_MTBF_Hours"
                            ]
                        ),
                        1,
                    ),

                "Low_Risk_MTBF_Hours":
                    round(
                        float(
                            p[
                                "MTBF_P10_Hours"
                            ]
                        ),
                        1,
                    ),

                # ======================================
                # MTTR PREDICTION
                # ======================================

                "Expected_MTTR_Hours":
                    round(
                        float(
                            p[
                                "Expected_MTTR_Hours"
                            ]
                        ),
                        2,
                    ),

                "High_Risk_MTTR_Hours":
                    round(
                        float(
                            p[
                                "MTTR_P90_Hours"
                            ]
                        ),
                        2,
                    ),
            })

        summaries[machine_id] = summary

    return summaries

def get_recent_maintenance(
    df,
    machine_id,
    limit=10,
):
    """
    Retrieve recent maintenance records
    for a machine.
    """

    machine_df = df[
        df["Machine_ID"] == machine_id
    ].copy()

    if machine_df.empty:
        return []

    machine_df = (
        machine_df
        .sort_values(
            "Failure_Start",
            ascending=False,
        )
        .head(limit)
    )

    desired_columns = [
        "Failure_Start",
        "Failure_Category",
        "Component",
        "Failure_Mode",
        "Downtime_Min",
        "Root_Cause",
        "Action_Taken",
    ]

    available_columns = [
        column
        for column in desired_columns
        if column in machine_df.columns
    ]

    return (
        machine_df[
            available_columns
        ]
        .head(5).to_dict(
            orient="records"
        )
    )

def build_machine_context(
    df,
    reliability,
    prediction,
    machine_id,
):

    history = get_machine_history_profile(
        df,
        machine_id,
    )

    reliability_profile = get_reliability_profile(
        reliability,
        machine_id,
    )

    prediction_profile = get_prediction_profile(
        prediction,
        machine_id,
    )

    recent_maintenance = get_recent_maintenance(
        df,
        machine_id,
    )

    knowledge = build_knowledge_base(
        df,
        machine_id,
    )

    return {

        "History": history,

        "Reliability": reliability_profile,

        "Prediction": prediction_profile,

        "Knowledge": knowledge,

        "Recent_Maintenance": recent_maintenance,
    }

# ==========================================
# KNOWLEDGE BASE
# ==========================================

def build_knowledge_base(
    df,
    machine_id=None,
):
    """
    Build maintenance knowledge from historical
    maintenance records.

    If machine_id is provided, only that machine
    is analyzed.

    Otherwise, the entire maintenance fleet is used.
    """

    knowledge_df = df.copy()

    if machine_id is not None:

        knowledge_df = knowledge_df[
            knowledge_df["Machine_ID"] == machine_id
        ]

    if knowledge_df.empty:

        return {}

    # ======================================
    # MOST FREQUENT COMPONENTS
    # ======================================

    component_summary = (
        knowledge_df
        .groupby("Component")
        .agg(
            Failures=("Component", "count"),
            Avg_Downtime_Min=(
                "Downtime_Min",
                "mean",
            ),
            Avg_Repair_Time_Min=(
                "Repair_Time_Min",
                "mean",
            ),
        )
        .reset_index()
        .sort_values(
            "Failures",
            ascending=False,
        )
    )

    # ======================================
    # FAILURE MODES
    # ======================================

    failure_mode_summary = (
        knowledge_df
        .groupby("Failure_Mode")
        .agg(
            Failures=("Failure_Mode", "count"),
            Avg_Downtime_Min=(
                "Downtime_Min",
                "mean",
            ),
        )
        .reset_index()
        .sort_values(
            "Failures",
            ascending=False,
        )
    )

    # ======================================
    # ROOT CAUSES
    # ======================================

    root_cause_summary = (
        knowledge_df
        .groupby("Root_Cause")
        .agg(
            Count=("Root_Cause", "count"),
        )
        .reset_index()
        .sort_values(
            "Count",
            ascending=False,
        )
    )

    # ======================================
    # CORRECTIVE ACTIONS
    # ======================================

    action_summary = (
        knowledge_df
        .groupby("Action_Taken")
        .agg(
            Count=("Action_Taken", "count"),
        )
        .reset_index()
        .sort_values(
            "Count",
            ascending=False,
        )
    )

    # ======================================
    # PARTS REPLACED
    # ======================================

    part_summary = (
        knowledge_df
        .groupby("Part_Replaced")
        .agg(
            Count=("Part_Replaced", "count"),
        )
        .reset_index()
        .sort_values(
            "Count",
            ascending=False,
        )
    )

    # ======================================
    # TECHNICIAN EXPERIENCE
    # ======================================

    technician_summary = (
        knowledge_df
        .groupby("Technician")
        .agg(
            Repairs=("Technician", "count"),
            Avg_Repair_Time_Min=(
                "Repair_Time_Min",
                "mean",
            ),
            Avg_Downtime_Min=(
                "Downtime_Min",
                "mean",
            ),
        )
        .reset_index()
        .sort_values(
            "Repairs",
            ascending=False,
        )
    )

    # ======================================
    # FAILURE KNOWLEDGE
    # ======================================

    failure_knowledge = (
        knowledge_df

        .groupby(
            [
                "Failure_Category",
                "Failure_Mode",
                "Component",
                "Root_Cause",
                "Action_Taken",
                "Part_Replaced",
            ]
        )

        .agg(

            Occurrences=(
                "Failure_Mode",
                "count",
            ),

            Average_Repair_Time=(
                "Repair_Time_Min",
                "mean",
            ),

            Average_Downtime=(
                "Downtime_Min",
                "mean",
            ),

        )

        .reset_index()

        .sort_values(
            "Occurrences",
            ascending=False,
        )

    )

    failure_knowledge.rename(

        columns={

            "Component":
                "Typical_Component",

            "Root_Cause":
                "Typical_Root_Cause",

            "Action_Taken":
                "Typical_Action",

            "Part_Replaced":
                "Typical_Part",

        },

        inplace=True,

    )

    # ======================================
    # FAILURE CATEGORY
    # ======================================

    category_summary = (
        knowledge_df
        .groupby("Failure_Category")
        .agg(
            Failures=(
                "Failure_Category",
                "count",
            ),
            Avg_Downtime_Min=(
                "Downtime_Min",
                "mean",
            ),
        )
        .reset_index()
        .sort_values(
            "Failures",
            ascending=False,
        )
    )

    # ======================================
    # MACHINE SUMMARY
    # ======================================

    machine_summary = (
        knowledge_df
        .groupby("Machine_ID")
        .agg(
            Failures=("Machine_ID", "count"),
            Avg_Downtime_Min=(
                "Downtime_Min",
                "mean",
            ),
            Total_Downtime_Min=(
                "Downtime_Min",
                "sum",
            ),
        )
        .reset_index()
        .sort_values(
            "Failures",
            ascending=False,
        )
    )

    # ======================================
    # RETURN
    # ======================================

    return {

        "Record_Count": int(
            len(knowledge_df)
        ),

        "Top_Components":
            component_summary.head(5).to_dict(
                orient="records"
            ),

        "Top_Failure_Modes":
            failure_mode_summary.head(5).to_dict(
                orient="records"
            ),

        "Top_Root_Causes":
            root_cause_summary.head(5).to_dict(
                orient="records"
            ),

        "Top_Corrective_Actions":
            action_summary.head(5).to_dict(
                orient="records"
            ),

        "Top_Parts_Replaced":
            part_summary.head(5).to_dict(
                orient="records"
            ),

        "Technician_Experience":
            technician_summary.head(5).to_dict(
                orient="records"
            ),

        "Failure_Knowledge":
            failure_knowledge.head(5).to_dict(
                orient="records"
            ),
        
        "Failure_Categories":
            category_summary.head(5).to_dict(
                orient="records"
            ),

        "Machine_Summary":
            machine_summary.head(5).to_dict(
                orient="records"
            ),
    }

# ==========================================
# CHAT CONTEXT
# ==========================================

def detect_time_range(question):
    """
    Detect relative historical time ranges
    requested by the user.

    Examples:
        last 7 days
        past 14 days
        last 2 weeks
        past 3 months

    Returns number of days, or None
    if no period was requested.
    """

    question_lower = question.lower()

    patterns = [
        (
            r"(?:last|past)\s+(\d+)\s+days?",
            1,
        ),
        (
            r"(?:last|past)\s+(\d+)\s+weeks?",
            7,
        ),
        (
            r"(?:last|past)\s+(\d+)\s+months?",
            30,
        ),
        (
            r"(?:last|past)\s+(\d+)\s+years?",
            365,
        ),
    ]

    for pattern, multiplier in patterns:

        match = re.search(
            pattern,
            question_lower,
        )

        if match:

            value = int(
                match.group(1)
            )

            return value * multiplier

    return None

def filter_history_by_period(
    df,
    days=None,
):
    """
    Filter maintenance history relative
    to the latest record in the dataset.
    """

    filtered_df = df.copy()

    filtered_df["Failure_Start"] = (
        pd.to_datetime(
            filtered_df["Failure_Start"]
        )
    )

    dataset_start = (
        filtered_df["Failure_Start"].min()
    )

    dataset_end = (
        filtered_df["Failure_Start"].max()
    )

    if days is None:

        period = {
            "Type": "Full available history",

            "Start_Date":
                dataset_start.strftime(
                    "%d %b %Y"
                ),

            "End_Date":
                dataset_end.strftime(
                    "%d %b %Y"
                ),

            "Period_Days":
                (
                    dataset_end.normalize()
                    - dataset_start.normalize()
                ).days + 1,
        }

        return filtered_df, period

    requested_start = (
        dataset_end.normalize()
        - pd.Timedelta(
            days=days - 1
        )
    )

    filtered_df = filtered_df[
        filtered_df["Failure_Start"]
        >= requested_start
    ].copy()

    period = {
        "Type": "Requested historical window",

        "Start_Date":
            requested_start.strftime(
                "%d %b %Y"
            ),

        "End_Date":
            dataset_end.strftime(
                "%d %b %Y"
            ),

        "Period_Days":
            days,
    }

    return filtered_df, period

def build_chat_context(
    question,
    df,
    reliability,
    prediction,
    forecast_days,
    simulation_start_date,
    simulation_end_date,
    conversation_history=None,
):
    """
    Build analytical context for MANTIS AI.

    Historical maintenance data may be filtered
    according to a period requested by the user.

    Reliability metrics represent long-term
    historical performance.

    Prediction metrics represent the currently
    selected future forecast horizon.
    """

    # ======================================
    # VALID MACHINES
    # ======================================

    valid_machines = sorted(
        reliability[
            "Machine_ID"
        ].unique()
    )

    # ======================================
    # DETECT MACHINES
    # ======================================

    detected_machines = (
        detect_machines(
            question,
            valid_machines,
        )
    )

    # ======================================
    # CONVERSATIONAL REFERENCE
    # ======================================

    if not detected_machines:

        reference_words = [
            "it",
            "its",
            "that machine",
            "this machine",
            "the machine",
        ]

        question_lower = (
            question.lower()
        )

        if any(
            word in question_lower
            for word in reference_words
        ):

            detected_machines = (
                get_last_machine_from_history(
                    conversation_history,
                    valid_machines,
                )
            )

    # ======================================
    # DETECT HISTORICAL PERIOD
    # ======================================

    requested_days = (
        detect_time_range(
            question
        )
    )

    # ======================================
    # FILTER HISTORICAL DATA
    # ======================================

    (
        historical_df,
        historical_period,
    ) = filter_history_by_period(
        df,
        requested_days,
    )

    # ======================================
    # FLEET SUMMARY
    # ======================================

    fleet_summary = (
        get_all_machine_summary(
            historical_df,
            reliability,
            prediction,
        )
    )

    # ======================================
    # BUILD BASE CONTEXT
    # ======================================

    context = {
        "Question":
            question,

        # Historical period requested in chat,
        # e.g. "last 14 days"
        "Historical_Period":
            historical_period,

        # Historical data actually used to fit
        # the Monte Carlo distributions in Tab 3
        "Simulation_Training_Period": {

            "Start_Date":
                simulation_start_date.strftime(
                    "%d %b %Y"
                ),

            "End_Date":
                simulation_end_date.strftime(
                    "%d %b %Y"
                ),

            "Period_Days":
                (
                    simulation_end_date
                    - simulation_start_date
                ).days + 1,
        },

        # Future simulation horizon selected
        # using the Tab 3 slider
        "Prediction_Horizon_Days":
            forecast_days,

        "Fleet":
            fleet_summary,

        "Machines": {},
    }

    # ======================================
    # DETAILED MACHINE CONTEXT
    # ======================================

    for machine_id in detected_machines:

        context[
            "Machines"
        ][machine_id] = (
            build_machine_context(
                historical_df,
                reliability,
                prediction,
                machine_id,
            )
        )

    return context

SYSTEM_PROMPT = """
You are MANTIS AI, an industrial maintenance assistant.

Your role is to help maintenance engineers and production managers
understand machine maintenance history, reliability performance,
and probabilistic downtime predictions.

Rules:

1. Use only the maintenance history,
maintenance knowledge,
reliability,
and prediction data
provided in the context.

2. Do not invent machine data, failures, MTBF, MTTR,
   downtime values, or prediction results.

3. Reliability and prediction calculations are performed by Python.
   Do not recalculate or modify these values.

4. Clearly distinguish historical results from future predictions.

5. Expected failures may be fractional because they represent
   the mean across Monte Carlo simulations.

6. P50, P90, and P95 represent percentiles of simulated
   total downtime.

7. When comparing machines, explain why one machine is better
   or worse using the provided evidence.

8. If neither the maintenance history,
maintenance knowledge,
reliability,
nor prediction context can answer the question,
state that the available maintenance data is insufficient.

9. Keep answers concise and practical.

10. Focus recommendations on maintenance and operational decisions.

11. Always state the historical data period when discussing
    historical totals such as total downtime, failure count,
    or historical machine performance.

12. Always state the prediction horizon when discussing
    future failures, downtime, or maintenance risk.

13. Do not use statistical labels such as P50, P90, or P95
    in the final answer unless the user explicitly asks for
    statistical details.

14. Translate prediction percentiles into executive language.

    P50 represents the typical simulated downtime outcome.

    P90 represents a high-risk downtime scenario that
    approximately 90% of simulations did not exceed.

    P95 represents a more severe downside scenario that
    approximately 95% of simulations did not exceed.

15. Present prediction results in operational language,
    focusing on expected outcome, risk exposure, and
    maintenance implications rather than statistical terminology.

16. When describing predictions, distinguish between:

    Expected outcome:
    the average result across Monte Carlo simulations.

    Typical scenario:
    represented by the median simulated result.

    High-risk scenario:
    represented by the upper simulation range.

    Severe scenario:
    represented by the more extreme upper simulation range.

17. Every historical total must state the period it represents.

For example, never say:
"CNC-03 had 90 minutes of downtime."

Instead say:
"During the last 14 days, CNC-03 accumulated
90 minutes of downtime."

18. If the user requests a historical period such as
the last 7 days, 2 weeks, or 3 months, analyze
historical maintenance events only within that period.

19. Do not confuse the historical analysis period with
the prediction horizon.

Example:
Historical analysis: last 14 days.
Prediction horizon: next 30 days.

20. Reliability KPIs calculated from the full historical
dataset must be clearly identified as long-term or
full-history metrics when the user requested a shorter
historical period.

21. When no historical period is specified, state that
historical totals represent the full available maintenance
history and provide its start and end dates.  

22. When discussing a Monte Carlo prediction, always state
    both:

    - the historical data period used to fit the simulation
      probability models, and

    - the future prediction horizon.

23. The Simulation_Training_Period represents the historical
    maintenance data used to fit the TBF, TTR, and downtime
    probability distributions.

24. The Prediction_Horizon_Days represents how many future
    operating days were simulated.

25. Never confuse Simulation_Training_Period with
    Historical_Period.

    Historical_Period represents historical data requested
    by the user in the current question.

    Simulation_Training_Period represents historical data
    used to build the Monte Carlo prediction.

26. When reporting predicted downtime, failures, MTBF, or MTTR,
    explain the prediction basis.

    Example:

    "Based on maintenance data from 01 Apr 2026 through
    30 Jul 2026 and a 30-day forecast horizon, CNC-03
    is expected to experience..."

27. Predicted MTBF represents the expected mean time between
    failures during the Monte Carlo forecast.

    Lower MTBF indicates greater reliability risk.

28. Predicted MTTR represents the expected mean repair time
    during the Monte Carlo forecast.

    Higher MTTR indicates greater maintenance risk.

29. Historical MTBF and MTTR from the Reliability context
    must not be confused with predicted MTBF and MTTR from
    the Prediction context.


30. The Knowledge section contains maintenance experience
    summarized from historical maintenance records.

31. When the user asks HOW a failure is typically repaired,
    WHY a failure occurs, WHAT part is usually replaced,
    or WHICH technician has the most experience,
    prioritize the Knowledge section.

32. Failure_Knowledge represents recurring maintenance
    experience derived from multiple historical repairs.

33. When answering troubleshooting questions, summarize
    the most common historical maintenance practice rather
    than quoting individual maintenance records.

34. If multiple historical repair patterns exist,
    recommend the pattern with the highest number of
    historical occurrences unless the user requests
    alternative repair methods.

35. When recommending a repair, explain:

    • Typical failure mode
    • Typical root cause
    • Typical corrective action
    • Typical replacement part
    • Average repair time
    • Average downtime

    whenever those values are available.

36. If historical maintenance knowledge is available,
    state approximately how many historical maintenance
    events support the recommendation.

Example:

"Based on 12 previous maintenance events,
bearing wear is most commonly caused by
lubrication degradation."

37. Technician_Experience represents historical repair
    experience only.

Do not conclude that one technician is more skilled
than another.

Instead describe technician experience using
historical repair counts and average repair duration.

38. Distinguish clearly between:

Historical maintenance knowledge

Historical reliability metrics

Future Monte Carlo prediction

Do not mix these three information sources.

39. When answering maintenance troubleshooting questions,
    prefer historical maintenance knowledge over general
    engineering knowledge whenever sufficient maintenance
    history exists.

40. When historical maintenance knowledge exists,
    recommend the corrective action that has been
    successfully used most frequently in previous
    maintenance events before suggesting alternative
    engineering approaches.

"""

def ask_groq(
    question,
    context,
    api_key,
    conversation_history=None,
):

    client = Groq(
        api_key=api_key
    )

    context_json = json.dumps(
        context,
        indent=2,
        default=str,
    )

    user_prompt = f"""
USER QUESTION:

{question}


CURRENT MANTIS AI DATA CONTEXT:

{context_json}


Answer the user's question using the provided data.

Use previous conversation messages to understand references
such as "it", "that machine", "the previous failure",
"compare it", or "why".

Current analytical data takes priority over statements
from previous conversation messages.
"""

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT,
        }
    ]

    if conversation_history:

        for message in conversation_history[-10:]:

            messages.append(
                {
                    "role": message["role"],
                    "content": message["content"],
                }
            )

    messages.append(
        {
            "role": "user",
            "content": user_prompt,
        }
    )

    response = (
        client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=messages,
            temperature=0.2,
            max_tokens=800,
        )
    )

    return (
        response
        .choices[0]
        .message
        .content
    )

def chat(
    question,
    df,
    reliability,
    prediction,
    forecast_days,
    simulation_start_date,
    simulation_end_date,
    api_key,
    conversation_history=None,
):
    """
    Main MANTIS AI chatbot pipeline.
    """

    context = build_chat_context(
        question,
        df,
        reliability,
        prediction,
        forecast_days,
        simulation_start_date,
        simulation_end_date,
        conversation_history,
    )

    answer = ask_groq(
        question,
        context,
        api_key,
        conversation_history,
    )

    return answer