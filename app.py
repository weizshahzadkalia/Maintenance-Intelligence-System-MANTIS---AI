import pandas as pd
import streamlit as st
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import altair as alt
from datetime import datetime
import os
import json

from plotly.subplots import make_subplots
from src.maintenance_reader import extract_maintenance_form

from src.reliability import (
    load_data,
    reliability_summary,
    failure_category_summary,
)

from src.prediction import (
    get_tbf,
    get_ttr,
    get_downtime,
    fit_all_machines,
    simulate_all_machines,
)

from src.chatbot import chat

csv_path = "data/maintenance_log.csv"

def save_maintenance_record(record, csv_path):

    """
    Save one maintenance event into the maintenance log.
    Creates the CSV automatically if it does not exist.
    """

    new_row = pd.DataFrame([record])

    if os.path.exists(csv_path):

        df = pd.read_csv(csv_path)

        df = pd.concat(
            [df, new_row],
            ignore_index=True,
        )

    else:

        df = new_row

    df.to_csv(
        csv_path,
        index=False,
    )

def append_record(record, csv_path):

    new_row = pd.DataFrame([record])

    if os.path.exists(csv_path):

        df = pd.read_csv(csv_path)

        df = pd.concat(
            [df, new_row],
            ignore_index=True,
        )

    else:

        df = new_row

    df.to_csv(
        csv_path,
        index=False,
    )

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AI Maintenance Intelligence",
    page_icon="⚙️",
    layout="wide",
)


# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_app_data():

    maintenance = load_data()

    machine_master = pd.read_csv(
        "data/machine_master.csv"
    )

    return maintenance, machine_master


df, machine_master = load_app_data()


# ==========================================
# CALCULATE RELIABILITY
# ==========================================

@st.cache_data
def calculate_reliability(df_input):
    return reliability_summary(df_input)


reliability = calculate_reliability(df)

# ==========================================
# CACHED MONTE CARLO PREDICTION
# ==========================================

@st.cache_data(
    show_spinner=False
)
def calculate_prediction(
    df,
    historical_start_date,
    forecast_days,
    simulations=10000,
):

    # ======================================
    # HISTORICAL WINDOW
    # ======================================

    latest_date = (
        df["Failure_Start"]
        .max()
        .date()
    )

    prediction_history = df[
        (
            df["Failure_Start"].dt.date
            >= historical_start_date
        )
        &
        (
            df["Failure_Start"].dt.date
            <= latest_date
        )
    ].copy()

    # ======================================
    # FIT DISTRIBUTIONS
    # ======================================

    tbf_results, tbf_models = (
        fit_all_machines(
            prediction_history,
            get_tbf,
        )
    )

    downtime_results, downtime_models = (
        fit_all_machines(
            prediction_history,
            get_downtime,
        )
    )

    ttr_results, ttr_models = (
        fit_all_machines(
            prediction_history,
            get_ttr,
        )
    )

    # ======================================
    # FORECAST HORIZON
    # ======================================

    operating_hours_per_day = 22.5

    forecast_hours = (
        forecast_days
        * operating_hours_per_day
    )

    # ======================================
    # MONTE CARLO
    # ======================================

    prediction, simulation_data = (
        simulate_all_machines(
            prediction_history,
            tbf_models,
            ttr_models,
            downtime_models,
            forecast_hours,
            simulations=simulations,
        )
    )

    # ======================================
    # RETURN
    # ======================================

    return (
        prediction,
        simulation_data,
        prediction_history,
        tbf_models,
        downtime_models,
        ttr_models,
        latest_date,
    )


# ==========================================
# TITLE
# ==========================================

st.title(
    "⚙️ AI Maintenance Intelligence"
)

st.caption(
    "Reliability analysis and probabilistic downtime prediction"
)


# ==========================================
# TABS
# ==========================================

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Dashboard",
        "Machine Information",
        "Prediction",
        "AI Assistant",
        "Maintenance Log",
    ]
)

# ==========================================
# RESET DASHBOARD FILTER
# ==========================================

def reset_dashboard_filters(
    min_date,
    max_date,
    machine_list,
    category_list
):
    st.session_state["dashboard_start_date"] = min_date
    st.session_state["dashboard_end_date"] = max_date

    st.session_state["dashboard_all_machines"] = True
    st.session_state["dashboard_all_categories"] = True

    for machine in machine_list:
        st.session_state[f"dashboard_machine_{machine}"] = True

    for category in category_list:
        st.session_state[f"dashboard_category_{category}"] = True


# ==========================================
# TAB 1 - MAINTENANCE DASHBOARD
# ==========================================

with tab1:

    # ==========================================================
    # FILTER OPTIONS
    # ==========================================================

    machine_list = sorted(
        df["Machine_ID"]
        .dropna()
        .unique()
        .tolist()
    )

    category_list = sorted(
        df["Failure_Category"]
        .dropna()
        .unique()
        .tolist()
    )

    min_date = df["Failure_Start"].min().date()
    max_date = df["Failure_Start"].max().date()

    # ==========================================================
    # TAB 1 LAYOUT
    # Narrower filter panel
    # ==========================================================

    filter_col, dashboard_col = st.columns(
        [0.85, 5.15],
        gap="medium"
    )

    # ==========================================================
    # LEFT PANEL - FILTERS
    # ==========================================================

    with filter_col:

        st.subheader("Filters")

        # ------------------------------------------------------
        # DATE FILTER
        # ------------------------------------------------------

        start_date = st.date_input(
            "Start Date",
            value=min_date,
            min_value=min_date,
            max_value=max_date,
            key="dashboard_start_date"
        )

        end_date = st.date_input(
            "End Date",
            value=max_date,
            min_value=min_date,
            max_value=max_date,
            key="dashboard_end_date"
        )

        st.divider()

        # ------------------------------------------------------
        # MACHINE FILTER
        # ------------------------------------------------------

        st.markdown("**Machine**")

        select_all_machines = st.checkbox(
            "All Machines",
            value=True,
            key="dashboard_all_machines"
        )

        selected_machine = []

        # Single column because filter panel is now narrower

        for machine in machine_list:

            checked = st.checkbox(
                machine,
                value=select_all_machines,
                key=f"dashboard_machine_{machine}"
            )

            if checked:
                selected_machine.append(machine)

        st.divider()

        # ------------------------------------------------------
        # FAILURE CATEGORY FILTER
        # ------------------------------------------------------

        st.markdown("**Failure Category**")

        select_all_categories = st.checkbox(
            "All Categories",
            value=True,
            key="dashboard_all_categories"
        )

        selected_category = []

        for category in category_list:

            checked = st.checkbox(
                category,
                value=select_all_categories,
                key=f"dashboard_category_{category}"
            )

            if checked:
                selected_category.append(category)

        st.divider()

        # ------------------------------------------------------
        # RESET FILTER
        # ------------------------------------------------------

        st.button(
            "Reset Filters",
            use_container_width=True,
            on_click=reset_dashboard_filters,
            args=(
                min_date,
                max_date,
                machine_list,
                category_list
            )
        )

    # ==========================================================
    # RIGHT PANEL - DASHBOARD
    # ==========================================================

    with dashboard_col:

        st.header("Maintenance Dashboard")

        # ======================================================
        # FILTER VALIDATION
        # ======================================================

        if start_date > end_date:

            st.error(
                "Start Date cannot be later than End Date."
            )

        elif not selected_machine:

            st.warning(
                "Select at least one machine."
            )

        elif not selected_category:

            st.warning(
                "Select at least one failure category."
            )

        else:

            # ==================================================
            # FILTER DATA
            # ==================================================

            df_filtered = df[
                (df["Failure_Start"].dt.date >= start_date) &
                (df["Failure_Start"].dt.date <= end_date) &
                (df["Machine_ID"].isin(selected_machine)) &
                (df["Failure_Category"].isin(selected_category))
            ].copy()

            # Remove unused categorical levels

            for col in [
                "Machine_ID",
                "Failure_Category"
            ]:

                if isinstance(
                    df_filtered[col].dtype,
                    pd.CategoricalDtype
                ):

                    df_filtered[col] = (
                        df_filtered[col]
                        .cat.remove_unused_categories()
                    )

            # ==================================================
            # EMPTY DATA CHECK
            # ==================================================

            if df_filtered.empty:

                st.warning(
                    "No maintenance records match "
                    "the selected filters."
                )

            else:

                # ==============================================
                # RELIABILITY CALCULATION
                # ==============================================

                reliability_filtered = (
                    calculate_reliability(
                        df_filtered
                    )
                )

                # Defensive filtering

                reliability_filtered = (
                    reliability_filtered[
                        reliability_filtered[
                            "Machine_ID"
                        ].isin(
                            selected_machine
                        )
                    ]
                    .copy()
                )

                # ==============================================
                # KPI CALCULATIONS
                # ==============================================

                total_failures = len(
                    df_filtered
                )

                total_downtime = (
                    df_filtered[
                        "Downtime_Min"
                    ].sum()
                    / 60
                )

                fleet_mtbf = (
                    reliability_filtered[
                        "MTBF_Hours"
                    ].mean()
                )

                fleet_mttr = (
                    reliability_filtered[
                        "MTTR_Hours"
                    ].mean()
                )

                fleet_availability = (
                    reliability_filtered[
                        "Availability_Pct"
                    ].mean()
                )

                # ==============================================
                # KPI ROW
                # ==============================================

                kpi1, kpi2, kpi3, kpi4, kpi5 = (
                    st.columns(5)
                )

                kpi1.metric(
                    "Total Failures",
                    f"{total_failures:,}"
                )

                kpi2.metric(
                    "Total Downtime",
                    f"{total_downtime:,.1f} h"
                )

                kpi3.metric(
                    "MTBF",
                    f"{fleet_mtbf:,.1f} h"
                )

                kpi4.metric(
                    "MTTR",
                    f"{fleet_mttr:,.2f} h"
                )

                kpi5.metric(
                    "Availability",
                    f"{fleet_availability:,.1f}%"
                )

                st.divider()

                # ==============================================
                # ROW 1
                # MTBF + MTTR + TOTAL DOWNTIME
                # ==============================================

                row1_col1, row1_col2, row1_col3 = (
                    st.columns(3)
                )

                # ----------------------------------------------
                # MTBF
                # ----------------------------------------------

                with row1_col1:

                    st.subheader(
                        "MTBF by Machine"
                    )

                    mtbf_data = (
                        reliability_filtered[
                            [
                                "Machine_ID",
                                "MTBF_Hours"
                            ]
                        ]
                        .sort_values(
                            "Machine_ID"
                        )
                    )

                    fig_mtbf = px.bar(
                        mtbf_data,
                        x="Machine_ID",
                        y="MTBF_Hours",
                        labels={
                            "Machine_ID": "Machine",
                            "MTBF_Hours": "MTBF (h)"
                        }
                    )

                    fig_mtbf.update_traces(
                        texttemplate="%{y:.0f}",
                        textposition="outside"
                    )

                    fig_mtbf.update_layout(
                        height=380,
                        showlegend=False,
                        xaxis_title="",
                        yaxis_title="MTBF (h)",
                        margin=dict(
                            l=20,
                            r=20,
                            t=20,
                            b=20
                        )
                    )

                    st.plotly_chart(
                        fig_mtbf,
                        use_container_width=True
                    )

                # ----------------------------------------------
                # MTTR
                # ----------------------------------------------

                with row1_col2:

                    st.subheader(
                        "MTTR by Machine"
                    )

                    mttr_data = (
                        reliability_filtered[
                            [
                                "Machine_ID",
                                "MTTR_Hours"
                            ]
                        ]
                        .sort_values(
                            "Machine_ID"
                        )
                    )

                    fig_mttr = px.bar(
                        mttr_data,
                        x="Machine_ID",
                        y="MTTR_Hours",
                        labels={
                            "Machine_ID": "Machine",
                            "MTTR_Hours": "MTTR (h)"
                        }
                    )

                    fig_mttr.update_traces(
                        texttemplate="%{y:.2f}",
                        textposition="outside"
                    )

                    fig_mttr.update_layout(
                        height=380,
                        showlegend=False,
                        xaxis_title="",
                        yaxis_title="MTTR (h)",
                        margin=dict(
                            l=20,
                            r=20,
                            t=20,
                            b=20
                        )
                    )

                    st.plotly_chart(
                        fig_mttr,
                        use_container_width=True
                    )

                # ----------------------------------------------
                # TOTAL DOWNTIME
                # ----------------------------------------------

                with row1_col3:

                    st.subheader(
                        "Downtime by Machine"
                    )

                    downtime_data = (
                        reliability_filtered[
                            [
                                "Machine_ID",
                                "Total_Downtime_Hours"
                            ]
                        ]
                        .sort_values(
                            "Machine_ID"
                        )
                    )

                    fig_downtime = px.bar(
                        downtime_data,
                        x="Machine_ID",
                        y="Total_Downtime_Hours",
                        labels={
                            "Machine_ID": "Machine",
                            "Total_Downtime_Hours":
                                "Downtime (h)"
                        }
                    )

                    fig_downtime.update_traces(
                        texttemplate="%{y:.1f}",
                        textposition="outside"
                    )

                    fig_downtime.update_layout(
                        height=380,
                        showlegend=False,
                        xaxis_title="",
                        yaxis_title="Downtime (h)",
                        margin=dict(
                            l=20,
                            r=20,
                            t=20,
                            b=20
                        )
                    )

                    st.plotly_chart(
                        fig_downtime,
                        use_container_width=True
                    )

                # ==============================================
                # ROW 2
                # HEATMAP + SCATTER
                # ==============================================

                row2_col1, row2_col2 = (
                    st.columns(2)
                )

                # ----------------------------------------------
                # HEATMAP
                # ----------------------------------------------

                with row2_col1:

                    st.subheader(
                        "Downtime by Machine & Category"
                    )

                    heatmap_data = (
                        df_filtered
                        .groupby(
                            [
                                "Machine_ID",
                                "Failure_Category"
                            ],
                            observed=True
                        )[
                            "Downtime_Min"
                        ]
                        .sum()
                        .reset_index()
                    )

                    heatmap_pivot = (
                        heatmap_data
                        .pivot(
                            index="Machine_ID",
                            columns="Failure_Category",
                            values="Downtime_Min"
                        )
                        .fillna(0)
                    )

                    heatmap_pivot = (
                        heatmap_pivot
                        .reindex(
                            index=[
                                machine
                                for machine
                                in selected_machine
                                if machine
                                in heatmap_pivot.index
                            ],
                            columns=[
                                category
                                for category
                                in selected_category
                                if category
                                in heatmap_pivot.columns
                            ],
                            fill_value=0
                        )
                    )

                    fig_heatmap = px.imshow(
                        heatmap_pivot,
                        text_auto=".0f",
                        aspect="auto",

                        color_continuous_scale=[
                            [0.00, "#2ca25f"],
                            [0.25, "#99d8c9"],
                            [0.50, "#ffffb2"],
                            [0.75, "#fe9929"],
                            [1.00, "#de2d26"],
                        ],

                        zmin=0,

                        labels={
                            "x":
                                "Failure Category",

                            "y":
                                "Machine",

                            "color":
                                "Downtime (min)"
                        }
                    )

                    fig_heatmap.update_traces(
                        textfont=dict(
                            size=14
                        )
                    )

                    fig_heatmap.update_layout(

                        height=460,

                        xaxis_title_font=dict(
                            size=15
                        ),

                        yaxis_title_font=dict(
                            size=15
                        ),

                        xaxis_tickfont=dict(
                            size=13
                        ),

                        yaxis_tickfont=dict(
                            size=13
                        ),

                        coloraxis_colorbar=dict(

                            title=dict(
                                text="Downtime<br>(min)",
                                font=dict(
                                    size=13
                                )
                            ),

                            tickfont=dict(
                                size=12
                            )
                        ),

                        margin=dict(
                            l=20,
                            r=20,
                            t=20,
                            b=20
                        )
                    )

                    st.plotly_chart(
                        fig_heatmap,
                        use_container_width=True
                    )

                # ----------------------------------------------
                # SCATTER
                # ----------------------------------------------

                with row2_col2:

                    st.subheader(
                        "Occurrence vs Average Duration"
                    )

                    scatter_data = (
                        df_filtered
                        .groupby(
                            "Failure_Category",
                            observed=True
                        )
                        .agg(

                            Occurrence=(
                                "Failure_Category",
                                "size"
                            ),

                            Avg_Duration=(
                                "Downtime_Min",
                                "mean"
                            ),

                            Total_Downtime=(
                                "Downtime_Min",
                                "sum"
                            )
                        )
                        .reset_index()
                    )

                    fig_scatter = px.scatter(
                        scatter_data,

                        x="Occurrence",
                        y="Avg_Duration",

                        size="Total_Downtime",

                        color="Failure_Category",

                        text="Failure_Category",

                        hover_data={
                            "Occurrence": True,
                            "Avg_Duration": ":.1f",
                            "Total_Downtime": ":.0f"
                        },

                        labels={
                            "Occurrence":
                                "Failure Occurrences",

                            "Avg_Duration":
                                "Average Duration (min)",

                            "Total_Downtime":
                                "Total Downtime (min)"
                        }
                    )

                    # ------------------------------------------
                    # Median quadrant lines
                    # ------------------------------------------

                    median_occurrence = (
                        scatter_data[
                            "Occurrence"
                        ].median()
                    )

                    median_duration = (
                        scatter_data[
                            "Avg_Duration"
                        ].median()
                    )

                    fig_scatter.add_vline(
                        x=median_occurrence,
                        line_dash="dash",
                        opacity=0.5
                    )

                    fig_scatter.add_hline(
                        y=median_duration,
                        line_dash="dash",
                        opacity=0.5
                    )

                    fig_scatter.update_traces(
                        textposition="top center"
                    )

                    fig_scatter.update_layout(
                        height=460,
                        legend_title_text="Failure Category",
                        margin=dict(
                            l=20,
                            r=20,
                            t=20,
                            b=20
                        )
                    )

                    st.plotly_chart(
                        fig_scatter,
                        use_container_width=True
                    )

                # ==============================================
                # ROW 3
                # PARETO + RELIABILITY SUMMARY
                # ==============================================

                pareto_col, reliability_col = st.columns(
                    [0.45, 0.55],
                    gap="large"
                )


                # ==============================================
                # LEFT - FAILURE CATEGORY PARETO
                # ==============================================

                with pareto_col:

                    st.subheader(
                        "Downtime Pareto by Failure Category"
                    )

                    pareto_data = (
                        df_filtered
                        .groupby(
                            "Failure_Category",
                            observed=True
                        )
                        .agg(
                            Downtime_Min=(
                                "Downtime_Min",
                                "sum"
                            )
                        )
                        .reset_index()
                        .sort_values(
                            "Downtime_Min",
                            ascending=False
                        )
                    )

                    pareto_data["Cumulative_Downtime"] = (
                        pareto_data[
                            "Downtime_Min"
                        ].cumsum()
                    )

                    pareto_total = (
                        pareto_data[
                            "Downtime_Min"
                        ].sum()
                    )

                    pareto_data["Cumulative_Pct"] = (
                        pareto_data[
                            "Cumulative_Downtime"
                        ]
                        / pareto_total
                        * 100
                    )

                    # ------------------------------------------
                    # PARETO FIGURE
                    # ------------------------------------------

                    fig_pareto = make_subplots(
                        specs=[
                            [
                                {
                                    "secondary_y": True
                                }
                            ]
                        ]
                    )

                    # Downtime bars

                    fig_pareto.add_trace(

                        go.Bar(
                            x=pareto_data[
                                "Failure_Category"
                            ],

                            y=pareto_data[
                                "Downtime_Min"
                            ],

                            name="Downtime",

                            text=pareto_data[
                                "Downtime_Min"
                            ].round(0),

                            textposition="outside",

                            hovertemplate=(
                                "%{x}"
                                "<br>"
                                "Downtime: %{y:.0f} min"
                                "<extra></extra>"
                            )
                        ),

                        secondary_y=False
                    )

                    # Cumulative percentage

                    fig_pareto.add_trace(

                        go.Scatter(
                            x=pareto_data[
                                "Failure_Category"
                            ],

                            y=pareto_data[
                                "Cumulative_Pct"
                            ],

                            name="Cumulative %",

                            mode="lines+markers+text",

                            text=[
                                f"{value:.0f}%"
                                for value
                                in pareto_data[
                                    "Cumulative_Pct"
                                ]
                            ],

                            textposition="top center",

                            hovertemplate=(
                                "%{x}"
                                "<br>"
                                "Cumulative: %{y:.1f}%"
                                "<extra></extra>"
                            )
                        ),

                        secondary_y=True
                    )

                    # 80% Pareto reference line

                    fig_pareto.add_hline(
                        y=80,
                        line_dash="dash",
                        opacity=0.5,
                        secondary_y=True
                    )

                    # Left Y axis

                    fig_pareto.update_yaxes(
                        title_text="Downtime (min)",
                        secondary_y=False
                    )

                    # Right Y axis

                    fig_pareto.update_yaxes(
                        title_text="Cumulative %",
                        range=[0, 110],
                        ticksuffix="%",
                        secondary_y=True
                    )

                    fig_pareto.update_xaxes(
                        title_text="Failure Category"
                    )

                    fig_pareto.update_layout(

                        height=430,

                        legend=dict(
                            orientation="h",
                            yanchor="bottom",
                            y=1.02,
                            xanchor="right",
                            x=1
                        ),

                        margin=dict(
                            l=20,
                            r=20,
                            t=50,
                            b=20
                        )
                    )

                    st.plotly_chart(
                        fig_pareto,
                        use_container_width=True
                    )


                # ==============================================
                # RIGHT - MACHINE RELIABILITY SUMMARY
                # ==============================================

                with reliability_col:

                    st.subheader(
                        "Machine Reliability Summary"
                    )

                    reliability_display = (
                        reliability_filtered.copy()
                    )

                    reliability_display = (
                        reliability_display.rename(
                            columns={
                                "Machine_ID":
                                    "Machine",

                                "Failure_Count":
                                    "Failures",

                                "MTBF_Hours":
                                    "MTBF (h)",

                                "MTTR_Hours":
                                    "MTTR (h)",

                                "Availability_Pct":
                                    "Availability (%)",

                                "Total_Downtime_Hours":
                                    "Downtime (h)",

                                "Production_Loss":
                                    "Production Loss"
                            }
                        )
                    )

                    # ------------------------------------------
                    # ROUND VALUES
                    # ------------------------------------------

                    display_rounding = {
                        "MTBF (h)": 1,
                        "MTTR (h)": 2,
                        "Availability (%)": 1,
                        "Downtime (h)": 1,
                        "Production Loss": 0
                    }

                    for column, decimals in (
                        display_rounding.items()
                    ):

                        if column in reliability_display.columns:

                            reliability_display[column] = (
                                reliability_display[
                                    column
                                ].round(
                                    decimals
                                )
                            )

                    # ------------------------------------------
                    # CENTER TABLE
                    # ------------------------------------------

                    table_left, table_center, table_right = (
                        st.columns(
                            [0.03, 0.94, 0.03]
                        )
                    )

                    with table_center:

                        st.dataframe(

                            reliability_display,

                            hide_index=True,

                            use_container_width=True,

                            height=430,

                            column_config={

                                "Machine":
                                    st.column_config.TextColumn(
                                        "Machine"
                                    ),

                                "Failures":
                                    st.column_config.NumberColumn(
                                        "Failures",
                                        format="%d"
                                    ),

                                "MTBF (h)":
                                    st.column_config.NumberColumn(
                                        "MTBF (h)",
                                        format="%.1f"
                                    ),

                                "MTTR (h)":
                                    st.column_config.NumberColumn(
                                        "MTTR (h)",
                                        format="%.2f"
                                    ),

                                "Availability (%)":
                                    st.column_config.NumberColumn(
                                        "Availability (%)",
                                        format="%.1f%%"
                                    ),

                                "Downtime (h)":
                                    st.column_config.NumberColumn(
                                        "Downtime (h)",
                                        format="%.1f"
                                    ),

                                "Production Loss":
                                    st.column_config.NumberColumn(
                                        "Production Loss",
                                        format="%.0f"
                                    )
                            }
                        )
                # ==============================================
                # ROW 4
                # DOWNTIME TREND
                # ==============================================

                st.subheader(
                    "Downtime Trend"
                )

                trend_data = (
                    df_filtered.copy()
                )

                trend_data["Date"] = (
                    trend_data[
                        "Failure_Start"
                    ]
                    .dt.normalize()
                )

                trend = (
                    trend_data
                    .groupby(
                        "Date"
                    )[
                        "Downtime_Min"
                    ]
                    .sum()
                    .reset_index()
                    .sort_values(
                        "Date"
                    )
                )

                # ----------------------------------------------
                # COMPLETE DATE RANGE
                # ----------------------------------------------

                full_date_range = (
                    pd.DataFrame(
                        {
                            "Date":
                                pd.date_range(
                                    start=start_date,
                                    end=end_date,
                                    freq="D"
                                )
                        }
                    )
                )

                trend = (
                    full_date_range
                    .merge(
                        trend,
                        on="Date",
                        how="left"
                    )
                )

                trend[
                    "Downtime_Min"
                ] = (
                    trend[
                        "Downtime_Min"
                    ]
                    .fillna(0)
                )

                # ----------------------------------------------
                # 7-DAY ROLLING AVERAGE
                # ----------------------------------------------

                trend[
                    "Rolling_7D"
                ] = (
                    trend[
                        "Downtime_Min"
                    ]
                    .rolling(
                        window=7,
                        min_periods=1
                    )
                    .mean()
                )

                # ----------------------------------------------
                # TREND CHART
                # ----------------------------------------------

                fig_trend = go.Figure()

                fig_trend.add_trace(

                    go.Scatter(
                        x=trend["Date"],
                        y=trend["Downtime_Min"],

                        mode="lines",

                        name="Daily Downtime",

                        hovertemplate=(
                            "%{x|%d %b %Y}"
                            "<br>"
                            "Downtime: %{y:.0f} min"
                            "<extra></extra>"
                        )
                    )
                )

                fig_trend.add_trace(

                    go.Scatter(
                        x=trend["Date"],
                        y=trend["Rolling_7D"],

                        mode="lines",

                        name="7-Day Average",

                        line=dict(
                            width=3
                        ),

                        hovertemplate=(
                            "%{x|%d %b %Y}"
                            "<br>"
                            "7-Day Avg: %{y:.1f} min"
                            "<extra></extra>"
                        )
                    )
                )

                fig_trend.update_layout(
                    height=450,

                    xaxis_title="Date",

                    yaxis_title=(
                        "Downtime (min)"
                    ),

                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=1.02,
                        xanchor="right",
                        x=1
                    ),

                    hovermode="x unified",

                    margin=dict(
                        l=20,
                        r=20,
                        t=50,
                        b=20
                    )
                )

                st.plotly_chart(
                    fig_trend,
                    use_container_width=True
                )

# ==========================================
# TAB 2 - MACHINE INFORMATION
# ==========================================

with tab2:

    st.header(
        "Machine Information"
    )

    machines = sorted(
        df["Machine_ID"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_machine = (
        st.selectbox(
            "Select Machine",
            machines,
            key="machine_info",
        )
    )

    # --------------------------------------
    # MACHINE MASTER
    # --------------------------------------

    machine_info = (
        machine_master[
            machine_master["Machine_ID"]
            == selected_machine
        ]
    )

    st.subheader(
        "Machine Master"
    )

    st.dataframe(
        machine_info,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------
    # RELIABILITY KPI
    # --------------------------------------

    machine_reliability = (
        reliability[
            reliability["Machine_ID"]
            == selected_machine
        ].iloc[0]
    )

    col1, col2, col3, col4 = (
        st.columns(4)
    )

    col1.metric(
        "Failures",
        int(
            machine_reliability[
                "Failure_Count"
            ]
        ),
    )

    col2.metric(
        "MTBF",
        f"""
        {machine_reliability['MTBF_Hours']:.1f} h
        """,
    )

    col3.metric(
        "MTTR",
        f"""
        {machine_reliability['MTTR_Hours']:.2f} h
        """,
    )

    col4.metric(
        "Availability",
        f"""
        {machine_reliability['Availability_Pct']:.2f}%
        """,
    )

    st.divider()

    # --------------------------------------
    # FAILURE MODES
    # --------------------------------------

    machine_history = (
        df[
            df["Machine_ID"]
            == selected_machine
        ]
    )

    st.subheader(
        "Top Failure Modes"
    )

    failure_modes = (
        machine_history[
            "Failure_Mode"
        ]
        .value_counts()
        .head(10)
    )

    st.bar_chart(
        failure_modes
    )

    # --------------------------------------
    # HISTORY
    # --------------------------------------

    st.subheader(
        "Maintenance History"
    )

    history_columns = [
        "Failure_Start",
        "Failure_Category",
        "Component",
        "Failure_Mode",
        "Downtime_Min",
        "Root_Cause",
        "Action_Taken",
    ]

    history = (
        machine_history[
            history_columns
        ]
        .sort_values(
            "Failure_Start",
            ascending=False,
        )
    )

    st.dataframe(
        history,
        use_container_width=True,
        hide_index=True,
    )

# ==========================================
# TAB 3 - PREDICTION
# ==========================================

with tab3:

    st.header(
        "Maintenance Risk Prediction"
    )

    st.caption(
        "Monte Carlo forecast using machine-specific "
        "TBF, downtime, and repair-time probability models."
    )

    # ==========================================================
    # SIMULATION SETTINGS
    # ==========================================================

    st.subheader(
        "Simulation Settings"
    )

    # Historical data boundaries

    earliest_date = (
        df["Failure_Start"]
        .min()
        .date()
    )

    latest_date = (
        df["Failure_Start"]
        .max()
        .date()
    )

    setting_col1, setting_col2, setting_col3 = (
        st.columns([1, 2, 0.8])
    )

    # ----------------------------------------------------------
    # HISTORICAL DATA START
    # ----------------------------------------------------------

    with setting_col1:

        historical_start_date = (
            st.date_input(
                "Historical Data Start",
                value=earliest_date,
                min_value=earliest_date,
                max_value=latest_date,
                key="prediction_history_start"
            )
        )

        st.caption(
            f"Data through "
            f"{latest_date:%d %b %Y}"
        )

    # ----------------------------------------------------------
    # FORECAST HORIZON
    # ----------------------------------------------------------

    with setting_col2:

        forecast_days = st.slider(
            "Forecast Horizon (Days)",
            min_value=7,
            max_value=90,
            value=30,
            step=1,
        )

    # ==========================================================
    # RUN / LOAD CACHED MONTE CARLO PREDICTION
    # ==========================================================

    with setting_col3:

        st.write("")      # spacing
        st.write("")

        run_prediction = st.button(
            "▶ Run Forecast",
            type="primary",
            use_container_width=True,
        )

    # ==========================================================
    # RUN FORECAST
    # ==========================================================

    if run_prediction:

        with st.spinner(
            "Running Monte Carlo simulation..."
        ):

            result = calculate_prediction(
                df,
                historical_start_date,
                forecast_days,
                simulations=10000,
            )

        st.session_state["prediction_result"] = result

    # ==========================================================
    # LOAD LAST FORECAST
    # ==========================================================

    if "prediction_result" in st.session_state:

        (
            prediction,
            simulation_data,
            prediction_history,
            tbf_models_filtered,
            downtime_models_filtered,
            ttr_models_filtered,
            latest_date,

        ) = st.session_state["prediction_result"]

    else:

        st.info(
            "Select the historical period and forecast horizon, then click **Run Forecast**."
        )

        st.stop()

    # ==========================================================
    # FORECAST INFORMATION
    # ==========================================================

    operating_hours_per_day = 22.5

    forecast_hours = (
        forecast_days
        * operating_hours_per_day
    )

    # ==========================================================
    # SORT MACHINE ORDER
    # ==========================================================

    prediction = (
        prediction
        .sort_values(
            "Machine_ID"
        )
        .reset_index(
            drop=True
        )
    )

    # ==========================================================
    # SIMULATION INFORMATION
    # ==========================================================

    st.caption(
        f"Historical data: "
        f"{historical_start_date:%d %b %Y} – "
        f"{latest_date:%d %b %Y} | "
        f"Forecast horizon: {forecast_days} days "
        f"({forecast_hours:.0f} operating hours) | "
        f"10,000 simulations per machine"
    )

    st.divider()

    # ======================================================
    # HELPER FUNCTION
    # EXPECTED VALUE BAR CHART
    # ======================================================

    def create_expected_chart(
        data,
        value_column,
        y_title,
        decimals=1,
    ):

        chart_data = (
            data[
                [
                    "Machine_ID",
                    value_column
                ]
            ]
            .copy()
            .sort_values(
                "Machine_ID"
            )
        )

        fig = px.bar(
            chart_data,
            x="Machine_ID",
            y=value_column,
            text=value_column,
            labels={
                "Machine_ID":
                    "Machine",

                value_column:
                    y_title
            }
        )

        fig.update_traces(
            texttemplate=(
                f"%{{y:.{decimals}f}}"
            ),
            textposition="outside"
        )

        fig.update_layout(
            height=350,
            showlegend=False,
            xaxis_title="",
            yaxis_title=y_title,
            margin=dict(
                l=20,
                r=20,
                t=20,
                b=20
            )
        )

        return fig

    # ======================================================
    # HELPER FUNCTION
    # STANDARD RISK RANGE
    #
    # Used for Downtime and MTTR:
    # Expected -> P50 -> P90 -> P95
    # Higher = higher risk
    # ======================================================

    def create_upper_risk_chart(
        data,
        expected_column,
        p50_column,
        p90_column,
        p95_column,
        y_title,
    ):

        risk_data = (
            data[
                [
                    "Machine_ID",
                    expected_column,
                    p50_column,
                    p90_column,
                    p95_column,
                ]
            ]
            .copy()
            .sort_values(
                expected_column,
                ascending=False
            )
        )

        # ----------------------------------------------
        # RANGE
        # Expected -> P95
        # ----------------------------------------------

        risk_range = (
            alt.Chart(
                risk_data
            )
            .mark_bar(
                size=8,
                opacity=0.5
            )
            .encode(

                x=alt.X(
                    "Machine_ID:N",
                    title="Machine",
                    sort=alt.EncodingSortField(
                        field=expected_column,
                        order="descending"
                    )
                ),

                y=alt.Y(
                    f"{expected_column}:Q",
                    title=y_title
                ),

                y2=f"{p95_column}:Q",

                tooltip=[
                    "Machine_ID:N",

                    alt.Tooltip(
                        f"{expected_column}:Q",
                        title="Expected",
                        format=".2f"
                    ),

                    alt.Tooltip(
                        f"{p50_column}:Q",
                        title="P50",
                        format=".2f"
                    ),

                    alt.Tooltip(
                        f"{p90_column}:Q",
                        title="P90",
                        format=".2f"
                    ),

                    alt.Tooltip(
                        f"{p95_column}:Q",
                        title="P95",
                        format=".2f"
                    ),
                ]
            )
        )

        # ----------------------------------------------
        # EXPECTED
        # ----------------------------------------------

        expected_point = (
            alt.Chart(
                risk_data
            )
            .mark_point(
                filled=True,
                size=80,
                color="green"
            )
            .encode(
                x="Machine_ID:N",
                y=f"{expected_column}:Q"
            )
        )

        # ----------------------------------------------
        # P50
        # ----------------------------------------------

        p50_marker = (
            alt.Chart(
                risk_data
            )
            .mark_tick(
                size=25,
                thickness=3,
                color="yellow"
            )
            .encode(
                x="Machine_ID:N",
                y=f"{p50_column}:Q"
            )
        )

        # ----------------------------------------------
        # P90
        # ----------------------------------------------

        p90_marker = (
            alt.Chart(
                risk_data
            )
            .mark_tick(
                size=30,
                thickness=4,
                color="orange"
            )
            .encode(
                x="Machine_ID:N",
                y=f"{p90_column}:Q"
            )
        )

        # ----------------------------------------------
        # P95
        # ----------------------------------------------

        p95_point = (
            alt.Chart(
                risk_data
            )
            .mark_point(
                filled=True,
                size=80,
                color="red"
            )
            .encode(
                x="Machine_ID:N",
                y=f"{p95_column}:Q"
            )
        )

        chart = (
            risk_range
            + expected_point
            + p50_marker
            + p90_marker
            + p95_point
        ).properties(
            height=350
        )

        return chart

        # ======================================================
        # HELPER FUNCTION
        # MTBF RISK RANGE
        #
        # Lower MTBF = higher risk.
        # Therefore use P05 / P10 / P50.
        # ======================================================

    def create_mtbf_risk_chart(
        data
    ):

        risk_data = (
            data[
                [
                    "Machine_ID",
                    "Expected_MTBF_Hours",
                    "MTBF_P05_Hours",
                    "MTBF_P10_Hours",
                    "MTBF_P50_Hours",
                ]
            ]
            .copy()
            .sort_values(
                "Expected_MTBF_Hours",
                ascending=False
            )
        )

        # ----------------------------------------------
        # RANGE
        # P05 -> Expected
        # ----------------------------------------------

        risk_range = (
            alt.Chart(
                risk_data
            )
            .mark_bar(
                size=8,
                opacity=0.5
            )
            .encode(

                x=alt.X(
                    "Machine_ID:N",
                    title="Machine",
                    sort=alt.EncodingSortField(
                        field="Expected_MTBF_Hours",
                        order="descending"
                    )
                ),

                y=alt.Y(
                    "MTBF_P05_Hours:Q",
                    title="MTBF (Hours)"
                ),

                y2="Expected_MTBF_Hours:Q",

                tooltip=[
                    "Machine_ID:N",

                    alt.Tooltip(
                        "Expected_MTBF_Hours:Q",
                        title="Expected",
                        format=".2f"
                    ),

                    alt.Tooltip(
                        "MTBF_P50_Hours:Q",
                        title="P50",
                        format=".2f"
                    ),

                    alt.Tooltip(
                        "MTBF_P10_Hours:Q",
                        title="P10",
                        format=".2f"
                    ),

                    alt.Tooltip(
                        "MTBF_P05_Hours:Q",
                        title="P05",
                        format=".2f"
                    ),
                ]
            )
        )

        # ----------------------------------------------
        # EXPECTED
        # ----------------------------------------------

        expected_point = (
            alt.Chart(
                risk_data
            )
            .mark_point(
                filled=True,
                size=80,
                color="green"
            )
            .encode(
                x="Machine_ID:N",
                y="Expected_MTBF_Hours:Q"
            )
        )

        # ----------------------------------------------
        # P50
        # ----------------------------------------------

        p50_marker = (
            alt.Chart(
                risk_data
            )
            .mark_tick(
                size=25,
                thickness=3,
                color="yellow"
            )
            .encode(
                x="Machine_ID:N",
                y="MTBF_P50_Hours:Q"
            )
        )

        # ----------------------------------------------
        # P10
        # ----------------------------------------------

        p10_marker = (
            alt.Chart(
                risk_data
            )
            .mark_tick(
                size=30,
                thickness=4,
                color="orange"
            )
            .encode(
                x="Machine_ID:N",
                y="MTBF_P10_Hours:Q"
            )
        )

        # ----------------------------------------------
        # P05
        # ----------------------------------------------

        p05_point = (
            alt.Chart(
                risk_data
            )
            .mark_point(
                filled=True,
                size=80,
                color="red"
            )
            .encode(
                x="Machine_ID:N",
                y="MTBF_P05_Hours:Q"
            )
        )

        chart = (
            risk_range
            + expected_point
            + p50_marker
            + p10_marker
            + p05_point
        ).properties(
            height=350
        )

        return chart

    # ======================================================
    # HELPER FUNCTION
    # MODEL TABLE
    # ======================================================

    def create_model_table(
        models
    ):

        return pd.DataFrame(
            [
                {
                    "Machine":
                        machine_id,

                    "Distribution":
                        models[
                            machine_id
                        ]["Distribution"]
                }

                for machine_id
                in sorted(
                    models.keys()
                )
            ]
        )

    # ======================================================
    # ROW 1
    # EXPECTED FAILURES BY MACHINE
    # ======================================================

    st.subheader(
        "Expected Failures by Machine"
    )

    fig_failure = (
        create_expected_chart(
            prediction,
            "Expected_Failures",
            "Expected Failures",
            decimals=1
        )
    )

    fig_failure.update_layout(
        height=400,
        xaxis_title="Machine"
    )

    st.plotly_chart(
        fig_failure,
        use_container_width=True
    )

    # ======================================================
    # ROW 2
    # DOWNTIME
    # ======================================================

    st.subheader(
        "Downtime Forecast"
    )

    (
        downtime_col1,
        downtime_col2,
        downtime_col3

    ) = st.columns(
        [1.1, 1.6, 0.8],
        gap="large"
    )

    # ------------------------------------------------------
    # EXPECTED DOWNTIME
    # ------------------------------------------------------

    with downtime_col1:

        st.markdown(
            "**Expected Downtime by Machine**"
        )

        fig_downtime = (
            create_expected_chart(
                prediction,
                "Expected_Downtime_Hours",
                "Downtime (h)",
                decimals=1
            )
        )

        st.plotly_chart(
            fig_downtime,
            use_container_width=True
        )

    # ------------------------------------------------------
    # DOWNTIME RISK
    # ------------------------------------------------------

    with downtime_col2:

        st.markdown(
            "**Downtime Risk Range by Machine**"
        )

        downtime_risk = (
            create_upper_risk_chart(
                prediction,
                "Expected_Downtime_Hours",
                "Downtime_P50_Hours",
                "Downtime_P90_Hours",
                "Downtime_P95_Hours",
                "Downtime (Hours)"
            )
        )

        st.altair_chart(
            downtime_risk,
            use_container_width=True
        )

    # ------------------------------------------------------
    # DOWNTIME MODEL
    # ------------------------------------------------------

    with downtime_col3:

        st.markdown(
            "**Selected Probability Models**"
        )

        downtime_model_table = (
            create_model_table(
                downtime_models_filtered
            )
        )

        st.dataframe(
            downtime_model_table,
            hide_index=True,
            use_container_width=True,
            height=350
        )

    # ======================================================
    # ROW 3
    # MTBF
    # ======================================================

    st.subheader(
        "MTBF Forecast"
    )

    (
        mtbf_col1,
        mtbf_col2,
        mtbf_col3

    ) = st.columns(
        [1.1, 1.6, 0.8],
        gap="large"
    )

    # ------------------------------------------------------
    # EXPECTED MTBF
    # ------------------------------------------------------

    with mtbf_col1:

        st.markdown(
            "**Expected MTBF by Machine**"
        )

        fig_mtbf = (
            create_expected_chart(
                prediction,
                "Expected_MTBF_Hours",
                "MTBF (h)",
                decimals=1
            )
        )

        st.plotly_chart(
            fig_mtbf,
            use_container_width=True
        )

    # ------------------------------------------------------
    # MTBF RISK
    # ------------------------------------------------------

    with mtbf_col2:

        st.markdown(
            "**MTBF Risk Range by Machine**"
        )

        mtbf_risk = (
            create_mtbf_risk_chart(
                prediction
            )
        )

        st.altair_chart(
            mtbf_risk,
            use_container_width=True
        )

    # ------------------------------------------------------
    # TBF MODEL
    # ------------------------------------------------------

    with mtbf_col3:

        st.markdown(
            "**Selected Probability Models**"
        )

        tbf_model_table = (
            create_model_table(
                tbf_models_filtered
            )
        )

        st.dataframe(
            tbf_model_table,
            hide_index=True,
            use_container_width=True,
            height=350
        )

    # ======================================================
    # ROW 4
    # MTTR
    # ======================================================

    st.subheader(
        "MTTR Forecast"
    )

    (
        mttr_col1,
        mttr_col2,
        mttr_col3

    ) = st.columns(
        [1.1, 1.6, 0.8],
        gap="large"
    )

    # ------------------------------------------------------
    # EXPECTED MTTR
    # ------------------------------------------------------

    with mttr_col1:

        st.markdown(
            "**Expected MTTR by Machine**"
        )

        fig_mttr = (
            create_expected_chart(
                prediction,
                "Expected_MTTR_Hours",
                "MTTR (h)",
                decimals=2
            )
        )

        st.plotly_chart(
            fig_mttr,
            use_container_width=True
        )

    # ------------------------------------------------------
    # MTTR RISK
    # ------------------------------------------------------

    with mttr_col2:

        st.markdown(
            "**MTTR Risk Range by Machine**"
        )

        mttr_risk = (
            create_upper_risk_chart(
                prediction,
                "Expected_MTTR_Hours",
                "MTTR_P50_Hours",
                "MTTR_P90_Hours",
                "MTTR_P95_Hours",
                "MTTR (Hours)"
            )
        )

        st.altair_chart(
            mttr_risk,
            use_container_width=True
        )

    # ------------------------------------------------------
    # TTR MODEL
    # ------------------------------------------------------

    with mttr_col3:

        st.markdown(
            "**Selected Probability Models**"
        )

        ttr_model_table = (
            create_model_table(
                ttr_models_filtered
            )
        )

        st.dataframe(
            ttr_model_table,
            hide_index=True,
            use_container_width=True,
            height=350
        )

    # ======================================================
    # FOOTNOTE
    # ======================================================

    st.caption(
        "Downtime and MTTR risk use upper-tail percentiles "
        "(P50/P90/P95), where higher values represent greater "
        "risk. MTBF uses lower-tail percentiles "
        "(P50/P10/P05), because lower MTBF represents greater "
        "reliability risk."
    )

# ==========================================
# TAB 4 - AI ASSISTANT
# ==========================================

with tab4:

    st.header(
        "🤖 MANTIS AI Maintenance Assistant"
    )

    st.caption(
        f"Current prediction model: "
        f"{historical_start_date:%d %b %Y} – "
        f"{latest_date:%d %b %Y} historical data | "
        f"{forecast_days}-day forecast horizon"
    )

    # ======================================
    # CHAT HISTORY
    # ======================================

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )

    # ======================================
    # USER INPUT
    # ======================================

    question = st.chat_input(
        "Ask MANTIS AI..."
    )

    if question:

        st.session_state.messages.append(
            {
                "role": "user",
                "content": question,
            }
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message(
            "assistant"
        ):

            with st.spinner(
                "Analyzing maintenance data..."
            ):

                try:

                    answer = chat(
                        question,
                        df,
                        reliability,
                        prediction,

                        # Forecast horizon from Tab 3
                        forecast_days,

                        # Historical data window used
                        # for Monte Carlo fitting in Tab 3
                        historical_start_date,
                        latest_date,

                        st.secrets[
                            "GROQ_API_KEY"
                        ],

                        conversation_history=
                            st.session_state.messages[:-1],
                    )

                except Exception as error:

                    answer = (
                        "MANTIS AI could not complete "
                        f"the request: {error}"
                    )

            st.markdown(answer)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

# ==========================================
# TAB 5 - MAINTENANCE ENTRY
# ==========================================

with tab5:

    # ==========================================================
    # MAIN LAYOUT
    # ==========================================================

    # READ MAINTENANCE LOG
    st.subheader(
    "Maintenance Log"
        )

    history_file = "data/maintenance_log.csv"

    if os.path.exists(history_file):

        history_df = pd.read_csv(history_file)

        if history_df.empty:

            st.info("No maintenance records found.")

            st.stop()

    else:

        history_df = pd.DataFrame()

    # CONVERT FAILURE DATE

    history_df["Failure_Start"] = pd.to_datetime(
        history_df["Failure_Start"],
        errors="coerce",
    )

    history_df = history_df.dropna(
        subset=["Failure_Start"]
    )

    history_df["Failure_Date"] = (
        history_df["Failure_Start"].dt.date
    )

    # FILTER

    available_dates = sorted(

        history_df["Failure_Date"]
        .drop_duplicates()
        .tolist(),

        reverse=True,

    )

    selected_date = st.selectbox(

        "Failure Date",

        ["Latest 5"] + available_dates,

    )

    if selected_date == "Latest 5":

        display_df = history_df.sort_values(

            "Failure_Start",

            ascending=False,

        ).head(5)

    else:

        display_df = history_df[
            history_df["Failure_Date"] == selected_date
        ]

    with st.expander(
        "📋 Maintenance History",
        expanded=True,
    ):

        for _, row in display_df.iterrows():

            with st.expander(

                f'{row["Event_ID"]} | '
                f'{row["Machine_ID"]} | '
                f'{row["Failure_Category"]}',

                expanded=False,

            ):

                col1, col2 = st.columns(2)

                # ==========================================
                # GENERAL INFORMATION
                # ==========================================

                with col1:

                    st.markdown("#### General Information")

                    st.write("**Event ID:**", row["Event_ID"])
                    st.write("**Machine:**", row["Machine_ID"])
                    st.write("**Failure Start:**", row["Failure_Start"])
                    st.write("**Repair Start:**", row["Repair_Start"])
                    st.write("**Repair End:**", row["Repair_End"])
                    st.write("**Downtime:**", row["Downtime_Min"], "min")
                    st.write("**Repair Time:**", row["Repair_Time_Min"], "min")

                # ==========================================
                # FAILURE DETAIL
                # ==========================================

                with col2:

                    st.markdown("#### Failure Detail")

                    st.write("**Failure Category:**", row["Failure_Category"])
                    st.write("**Component:**", row["Component"])
                    st.write("**Failure Mode:**", row["Failure_Mode"])
                    st.write("**Part Replaced:**", row["Part_Replaced"])
                    st.write("**Technician:**", row["Technician"])
                    st.write("**Status:**", row["Status"])

                # ==========================================
                # DESCRIPTION
                # ==========================================

                st.markdown("#### Symptom")
                st.info(row["Symptom"])

                st.markdown("#### Root Cause")
                st.info(row["Root_Cause"])

                st.markdown("#### Corrective Action")
                st.info(row["Action_Taken"])

    st.divider()

    # 2ND LAYER OF THE LAYOUT - LEFT FOR THE OCR, RIGHT FOR MANUAL ENTRY
    upload_col, entry_col = st.columns(
        #[0.75, 1.45],
        [0.5, 0.5],
        gap="small",
    )

    # ==========================================================
    # LEFT COLUMN
    # MAINTENANCE FORM READER
    # ==========================================================

    # INITIALIZE FILE UPLOADER
    if "uploader_key" not in st.session_state:
        st.session_state["uploader_key"] = 0

    with upload_col:

        st.subheader(
            "📄 AI - OCR Form Reader"
        )

        st.caption(
            "Upload a completed maintenance form. "
            "The extracted information can be reviewed "
            "and edited before saving."
        )

        uploaded_form = st.file_uploader(
            "Upload Maintenance Form",
            type=[
                "jpg",
                "jpeg",
                "png",
                "pdf",
            ],
            key=f"maintenance_form_upload_{st.session_state['uploader_key']}",
        )

        # ======================================================
        # FILE PREVIEW
        # ======================================================

        if uploaded_form is not None:

            file_type = (
                uploaded_form.type
                if uploaded_form.type
                else ""
            )

            if file_type.startswith(
                "image/"
            ):

                st.image(
                    uploaded_form,
                    caption="Uploaded Maintenance Form",
                    use_container_width=True,
                )

            elif (
                file_type
                == "application/pdf"
            ):

                st.success(
                    f"PDF loaded: "
                    f"{uploaded_form.name}"
                )

            else:

                st.success(
                    f"File loaded: "
                    f"{uploaded_form.name}"
                )

            # ==================================================
            # READ FORM
            # ==================================================

            read_form = st.button(
                "Read Form",
                type="primary",
                use_container_width=True,
                key="read_maintenance_form",
            )

            if read_form:

                with st.spinner("Reading maintenance form..."):
                    try:
                        extracted_data = extract_maintenance_form(
                            uploaded_form,
                            st.secrets["GROQ_API_KEY"],
                        )

                        st.session_state["ocr_result"] = extracted_data

                        st.rerun()

                    except Exception as e:

                        st.error(
                            f"Unable to extract maintenance form.\n\n{e}"
                        )

            if "ocr_result" in st.session_state:

                extracted_data = st.session_state["ocr_result"]

                header = {
                    "Machine_ID": extracted_data["Machine_ID"],
                    "Maintenance_Date": extracted_data["Maintenance_Date"],
                }

                df_events = pd.DataFrame(
                    extracted_data["Events"]
                )

                st.success(
                    "Maintenance form successfully extracted."
                )

                st.caption(
                    "Review the extracted values before saving. "
                    "You can edit any incorrect values directly in the table."
                )

                col1, col2 = st.columns(2)

                with col1:

                    st.metric(
                        "Machine",
                        header["Machine_ID"],
                    )

                with col2:

                    st.metric(
                        "Maintenance Date",
                        header["Maintenance_Date"],
                    )

                st.caption(
                    "Review the extracted values before saving. "
                    "You can edit any value directly in the table."
                )

                edited_events = st.data_editor(
                    df_events,
                    use_container_width=True,
                    key="ocr_review_table",
                )

                if st.button(
                    "💾 Save All Events",
                    key="save_ocr_events",
                    use_container_width=True,
                ):

                    # Read last Event ID

                    if os.path.exists(csv_path):

                        df_existing = pd.read_csv(csv_path)

                        if len(df_existing) > 0:

                            last_id = df_existing.iloc[-1]["Event_ID"]

                            next_event_no = int(
                                last_id.split("-")[1]
                            ) + 1

                        else:

                            next_event_no = 1

                    else:

                        next_event_no = 1

                    # Save every OCR event
                    for _, row in edited_events.iterrows():

                        # ==========================================
                        # BUILD DATETIME
                        # ==========================================

                        failure_dt = pd.to_datetime(
                            f"{header['Maintenance_Date']} {row['Failure_Start']}"
                        )

                        repair_start_dt = pd.to_datetime(
                            f"{header['Maintenance_Date']} {row['Repair_Start']}"
                        )

                        repair_finish_dt = pd.to_datetime(
                            f"{header['Maintenance_Date']} {row['Repair_Finish']}"
                        )

                        # Handle overnight repair
                        if repair_finish_dt < repair_start_dt:

                            repair_finish_dt += pd.Timedelta(days=1)

                        # ==========================================
                        # CALCULATE TIME
                        # ==========================================

                        downtime_min = int(
                            (repair_finish_dt - failure_dt).total_seconds() / 60
                        )

                        repair_time_min = int(
                            (repair_finish_dt - repair_start_dt).total_seconds() / 60
                        )

                        # ==========================================
                        # EVENT ID
                        # ==========================================

                        event_id = f"EVT-{next_event_no:05d}"

                        # ==========================================
                        # CREATE EVENT
                        # ==========================================

                        event = {

                            "Event_ID": event_id,

                            "Machine_ID": header["Machine_ID"],

                            "Failure_Start": failure_dt,

                            "Repair_Start": repair_start_dt,

                            "Repair_End": repair_finish_dt,

                            "Downtime_Min": downtime_min,

                            "Repair_Time_Min": repair_time_min,

                            "Operating_Hours": 22.5,

                            "Failure_Category": row["Category"],

                            "Component": row["Component"],

                            "Failure_Mode": row["Failure_Mode"],

                            "Symptom": row["Observed_Symptom"],

                            "Root_Cause": row["Root_Cause"],

                            "Action_Taken": row["Corrective_Action"],

                            "Part_Replaced": row["Part_Replaced"],

                            "Maintenance_Type": "Corrective",

                            "Technician": "technician",

                            "Production_Loss_Qty": 0,

                            "Status": "Closed",

                        }

                        # ==========================================
                        # SAVE
                        # ==========================================

                        append_record(
                            event,
                            csv_path,
                        )

                        next_event_no += 1

                    del st.session_state["ocr_result"]

                    st.session_state["uploader_key"] += 1

                    st.success(
                        f"{len(edited_events)} maintenance events saved."
                    )

                    st.rerun()

                    # ==========================================
                    # OCR / GROQ VISION INTEGRATION
                    #
                    # We will replace this placeholder with:
                    #
                    # extracted_data = (
                    #     extract_maintenance_form(
                    #         uploaded_form,
                    #         st.secrets[
                    #             "GROQ_API_KEY"
                    #         ],
                    #     )
                    # )
                    #
                    # populate_entry_state(
                    #     extracted_data
                    # )
                    #
                    # st.rerun()
                    # ==========================================

        else:

            st.info(
                "Upload JPG, PNG, or PDF to use automatic "
                "form extraction. For manual entry, simply "
                "complete the record on the right."
            )

        # ======================================================
        # INSTRUCTIONS
        # ======================================================

        st.divider()

        st.markdown(
            "**Workflow**"
        )

        st.markdown(
            """
            1. Upload the maintenance form.
            2. Click **Read Form**.
            3. Verify the extracted values.
            4. Correct any values if necessary.
            5. Click **Save Maintenance Record**.

            For manual entry, skip steps 1–2.
            """
        )

    # ==========================================================
    # RIGHT COLUMN
    # MAINTENANCE ENTRY FORM
    # ==========================================================

    with entry_col:

        # ==========================================================
        # RESET FORM
        # ==========================================================

        if st.session_state.get("new_report_requested", False):

            st.session_state["new_report_requested"] = False
            st.session_state.pop("form_initialized", None)
            st.session_state["uploader_key"] += 1

            now = datetime.now().replace(
                second=0,
                microsecond=0,
            ).time()

            # Header
            st.session_state.pop("report_date", None)
            st.session_state.pop("report_machine", None)

            # Events
            for i in range(1, 6):

                prefix = f"event{i}"

                keys = [
                    f"{prefix}_failure_start",
                    f"{prefix}_repair_start",
                    f"{prefix}_repair_finish",
                    f"{prefix}_failure_category",
                    f"{prefix}_component",
                    f"{prefix}_failure_mode",
                    f"{prefix}_symptom",
                    f"{prefix}_root_cause",
                    f"{prefix}_action_taken",
                    f"{prefix}_part_replaced",
                    f"{prefix}_technician",
                    f"{prefix}_machine_test",
                ]

                for key in keys:
                    st.session_state.pop(key, None)

        # ==========================================================
        # DAILY MAINTENANCE LOG
        # ==========================================================

        st.subheader("📋 Manual Maintenance Log")

        st.caption(
            "Complete one maintenance report for one machine."
        )

        # ==========================================================
        # MASTER OPTIONS
        # ==========================================================

        machine_options = sorted(
            df["Machine_ID"].dropna().unique().tolist()
        )

        category_options = sorted(
            df["Failure_Category"].dropna().unique().tolist()
        )

        component_options = sorted(
            df["Component"].dropna().unique().tolist()
        )

        technician_options = sorted(
            df["Technician"].dropna().unique().tolist()
        )

        # ==========================================================
        # INITIALIZE FORM STATE
        # ==========================================================

        from datetime import datetime

        current_time = datetime.now().time().replace(
            second=0,
            microsecond=0,
        )

        if "form_initialized" not in st.session_state:

            st.session_state.form_initialized = True

            st.session_state.report_date = pd.Timestamp.today()
            st.session_state.report_machine = machine_options[0]

            for i in range(1, 6):

                prefix = f"event{i}"

                st.session_state[f"{prefix}_failure_start"] = current_time
                st.session_state[f"{prefix}_repair_start"] = current_time
                st.session_state[f"{prefix}_repair_finish"] = current_time

                st.session_state[f"{prefix}_failure_category"] = category_options[0]
                st.session_state[f"{prefix}_component"] = component_options[0]

                st.session_state[f"{prefix}_failure_mode"] = ""
                st.session_state[f"{prefix}_symptom"] = ""
                st.session_state[f"{prefix}_root_cause"] = ""
                st.session_state[f"{prefix}_action_taken"] = ""
                st.session_state[f"{prefix}_part_replaced"] = ""
                st.session_state[f"{prefix}_machine_test"] = "Closed"

        # ==========================================================
        # HEADER INFORMATION
        # ==========================================================

        with st.container(border=True):

            col1, col2 = st.columns(2)

            with col1:

                report_date = st.date_input(
                    "Report Date",
                    key="report_date",
                )

            with col2:

                report_machine = st.selectbox(
                    "Machine",
                    machine_options,
                    key="report_machine",
                )

        # ==========================================================
        # DOWNTIME EVENT
        # ==========================================================

        def render_downtime_event(
            event_no,
            expanded=False,
        ):

            prefix = f"event{event_no}"

            with st.expander(
                f"🔧 Downtime Event {event_no}",
                expanded=expanded,
            ):

                left_col, right_col = st.columns(
                    [1, 1],
                    gap="large",
                )

                # LEFT

                with left_col:

                    st.markdown("### Downtime Record")

                    c1, c2, c3 = st.columns(3)

                    with c1:
                        st.time_input(
                            "Failure Start",
                            key=f"{prefix}_failure_start",
                        )

                    with c2:
                        st.time_input(
                            "Repair Start",
                            key=f"{prefix}_repair_start",
                        )

                    with c3:
                        st.time_input(
                            "Repair Finish",
                            key=f"{prefix}_repair_finish",
                        )

                    c1, c2, c3 = st.columns(3)

                    with c1:
                        st.selectbox(
                            "Failure Category",
                            category_options,
                            key=f"{prefix}_failure_category",
                        )

                    with c2:
                        st.selectbox(
                            "Component",
                            component_options,
                            key=f"{prefix}_component",
                        )

                    with c3:
                        st.text_input(
                            "Failure Mode",
                            key=f"{prefix}_failure_mode",
                        )

                    st.text_area(
                        "Observed Symptom",
                        height=90,
                        key=f"{prefix}_symptom",
                    )

                # RIGHT

                with right_col:

                    st.markdown("### Maintenance Detail")

                    st.text_area(
                        "Root Cause",
                        height=90,
                        key=f"{prefix}_root_cause",
                    )

                    st.text_area(
                        "Corrective Action",
                        height=90,
                        key=f"{prefix}_action_taken",
                    )

                    c1, c2, c3 = st.columns([1, 1, 1])

                    with c1:
                        st.text_input(
                            "Part Replaced",
                            key=f"{prefix}_part_replaced",
                        )

                    with c2:
                        st.selectbox(
                            "Technician",
                            technician_options,
                            key=f"{prefix}_technician",
                        )

                    with c3:
                        st.selectbox(
                            "Machine Test",
                            ["Closed", "Un-closed"],
                            key=f"{prefix}_machine_test",
                        )

        # ==========================================================
        # RENDER EVENTS
        # ==========================================================

        for i in range(1, 6):

            render_downtime_event(
                event_no=i,
                expanded=(i == 1),
            )

        # ==========================================================
        # FOOTER
        # ==========================================================

        st.divider()

        col1, col2, col3, col4 = st.columns([1,2,2,1])

        with col1:

            new_report = st.button(
                "🆕 New Report",
                use_container_width=True,
            )

        with col4:

            save_report = st.button(
                "💾 Save",
                type="primary",
                use_container_width=True,
            )

        # ==========================================================
        # NEW REPORT
        # ==========================================================

        if new_report:

            st.session_state["new_report_requested"] = True
            st.rerun()

        # ==========================================================
        # SAVE REPORT (PHASE 2)
        # ==========================================================

        if save_report:

            report = {

                "Report Date": report_date,
                "Machine": report_machine,
                "Events": [],

            }

            # ==========================================
            # CSV Rows
            # ==========================================

            report_rows = []

            # ==========================================
            # Collect Downtime Events
            # ==========================================

            output_file = "data/maintenance_log.csv"

            if os.path.exists(output_file):

                existing_df = pd.read_csv(output_file)

                last_id = existing_df["Event_ID"].iloc[-1]

                next_event_no = int(last_id.split("-")[1]) + 1

            else:

                next_event_no = 1

            for i in range(1, 6):

                prefix = f"event{i}"

                # ==========================================================
                # CALCULATE DURATION
                # ==========================================================

                failure_start = st.session_state[f"{prefix}_failure_start"]
                repair_start = st.session_state[f"{prefix}_repair_start"]
                repair_finish = st.session_state[f"{prefix}_repair_finish"]

                failure_dt = datetime.combine(
                    report_date,
                    failure_start,
                )

                repair_start_dt = datetime.combine(
                    report_date,
                    repair_start,
                )

                repair_finish_dt = datetime.combine(
                    report_date,
                    repair_finish,
                )

                downtime_min = int(
                    (repair_finish_dt - failure_dt).total_seconds() / 60
                )

                repair_time_min = int(
                    (repair_finish_dt - repair_start_dt).total_seconds() / 60
                )

                # ==========================================================
                # EVENT RECORD
                # ==========================================================

                failure_dt = datetime.combine(report_date, failure_start)
                repair_start_dt = datetime.combine(report_date, repair_start)
                repair_finish_dt = datetime.combine(report_date, repair_finish)

                event_id = f"EVT-{next_event_no:05d}"

                event = {

                    "Event_ID": event_id,

                    "Machine_ID": report_machine,

                    "Failure_Start": failure_dt,
                    "Repair_Start": repair_start_dt,
                    "Repair_End": repair_finish_dt,

                    "Downtime_Min": downtime_min,

                    "Repair_Time_Min": repair_time_min,

                    "Operating_Hours": 22.5,

                    "Failure_Category":
                        st.session_state[f"{prefix}_failure_category"],

                    "Component":
                        st.session_state[f"{prefix}_component"],

                    "Failure_Mode":
                        st.session_state[f"{prefix}_failure_mode"],

                    "Symptom":
                        st.session_state[f"{prefix}_symptom"],

                    "Root_Cause":
                        st.session_state[f"{prefix}_root_cause"],

                    "Action_Taken":
                        st.session_state[f"{prefix}_action_taken"],

                    "Part_Replaced":
                        st.session_state[f"{prefix}_part_replaced"],

                    "Maintenance_Type": "Corrective",

                    "Technician":
                        st.session_state[f"{prefix}_technician"],

                    "Production_Loss_Qty": 0,

                    "Status":
                        st.session_state[f"{prefix}_machine_test"],

                }

                next_event_no += 1

                # ==========================================
                # Skip Empty Event
                # ==========================================

                if all(

                    str(event[field]).strip() == ""

                    for field in [

                        "Failure_Mode",

                        "Symptom",

                        "Root_Cause",

                        "Action_Taken",

                        "Part_Replaced",

                    ]

                ):

                    continue

                report["Events"].append(event)

                report_rows.append({

                    **event,

                })

            # ==========================================
            # Display Result
            # ==========================================

            st.success("Report successfully collected.")

            # ==========================================
            # CREATE DATAFRAME
            # ==========================================

            df_report = pd.DataFrame(report_rows)

            st.success(
                f"{len(df_report)} downtime event(s) collected."
            )

            output_file = "data/maintenance_log.csv"

            if os.path.exists(output_file):

                df_report.to_csv(
                    output_file,
                    mode="a",
                    header=False,
                    index=False,
                )

            else:

                df_report.to_csv(
                    output_file,
                    index=False,
                )

            st.success(
                f"✔ {len(df_report)} downtime event(s) saved successfully."
            )

            st.dataframe(
                df_report,
                use_container_width=True,
            )

            # Refresh page
            st.rerun()