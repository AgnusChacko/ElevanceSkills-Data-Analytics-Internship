
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Task 6 - Interactive Streamgraph",
    page_icon="📊",
    layout="wide"
)

st.title("Task 6: Interactive Streamgraph")
st.caption(
    "Monthly and cumulative install analysis "
    "with anomaly detection"
)

# --------------------------------------------------
# IST TIME RESTRICTION
# --------------------------------------------------

current_time = datetime.now(ZoneInfo("Asia/Kolkata"))

if not (16 <= current_time.hour < 18):
    st.warning(
        "This visualization is available only between "
        "4:00 PM and 6:00 PM IST."
    )
    st.stop()

# --------------------------------------------------
# LOAD PROCESSED DATA
# --------------------------------------------------

DATA_PATH = (
    Path(__file__).parent /
    "output" /
    "task6_monthly_analysis.csv"
)

if not DATA_PATH.exists():
    st.error(
        "Processed dataset not found. "
        "Check the output folder."
    )
    st.stop()

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Month"]
)

# --------------------------------------------------
# VALIDATE REQUIRED COLUMNS
# --------------------------------------------------

required_columns = [
    "Category",
    "Month",
    "Monthly_Installs",
    "Cumulative_Installs",
    "Growth_Percentage",
    "Rolling_Z_Score",
    "Is_Anomaly"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        f"Missing required columns: {missing_columns}"
    )
    st.stop()

# Ensure anomaly values are Boolean
df["Is_Anomaly"] = (
    df["Is_Anomaly"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({"true": True, "false": False})
    .fillna(False)
)

# --------------------------------------------------
# CATEGORY TRANSLATIONS
# --------------------------------------------------

translations = {
    "TRAVEL_AND_LOCAL": "Voyages et local",
    "PRODUCTIVITY": "Productividad",
    "PHOTOGRAPHY": "写真"
}

df["Category_Display"] = (
    df["Category"]
    .map(translations)
    .fillna(
        df["Category"]
        .str.replace("_", " ")
        .str.title()
    )
)

# --------------------------------------------------
# DASHBOARD SUMMARY
# --------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Eligible Categories",
    df["Category"].nunique()
)

col2.metric(
    "Timeline Months",
    df["Month"].nunique()
)

col3.metric(
    "Total Records",
    len(df)
)

col4.metric(
    "Detected Anomalies",
    int(df["Is_Anomaly"].sum())
)

st.divider()

# --------------------------------------------------
# DATA LIMITATION
# --------------------------------------------------

st.info(
    "Data note: The source dataset contains current "
    "cumulative install counts and app last-updated dates, "
    "not historical monthly installation records. "
    "Monthly values are therefore assigned to each app's "
    "last-updated month and should be interpreted as a "
    "proxy, not actual monthly installs."
)

# --------------------------------------------------
# METRIC SELECTOR
# --------------------------------------------------

metric_options = {
    "Monthly Installs": "Monthly_Installs",
    "Cumulative Installs": "Cumulative_Installs",
    "Growth Percentage": "Growth_Percentage"
}

selected_metric = st.selectbox(
    "Select Visualization Metric",
    list(metric_options.keys())
)

metric_column = metric_options[selected_metric]

# --------------------------------------------------
# PREPARE CHART DATA
# --------------------------------------------------

categories = sorted(
    df["Category_Display"].unique()
)

palette = [
    "#636EFA",
    "#EF553B",
    "#00CC96",
    "#AB63FA",
    "#FFA15A",
    "#19D3F3",
    "#FF6692",
    "#B6E880",
    "#FF97FF"
]

category_colors = {
    category: palette[i % len(palette)]
    for i, category in enumerate(categories)
}

pivot = (
    df.pivot_table(
        index="Month",
        columns="Category_Display",
        values=metric_column,
        aggfunc="sum"
    )
    .reindex(columns=categories)
    .sort_index()
)

if selected_metric != "Growth Percentage":
    pivot = pivot.fillna(0)

# --------------------------------------------------
# BUILD INTERACTIVE FIGURE
# --------------------------------------------------

fig = go.Figure()

is_growth = (
    selected_metric == "Growth Percentage"
)

# Calculate stacked positions for anomaly markers
stacked_positions = (
    pivot.fillna(0).cumsum(axis=1)
    - pivot.fillna(0) / 2
)

for category in categories:

    fig.add_trace(
        go.Scatter(
            x=pivot.index,
            y=pivot[category],
            name=category,
            mode="lines",
            stackgroup=(
                None if is_growth else "installs"
            ),
            fill=(
                "none" if is_growth else "tonexty"
            ),
            line=dict(
                color=category_colors[category],
                width=2 if is_growth else 0.8
            ),
            hovertemplate=(
                f"<b>{category}</b><br>"
                "Month: %{x|%b %Y}<br>"
                f"{selected_metric}: %{{y:,.2f}}"
                "<extra></extra>"
            )
        )
    )

# --------------------------------------------------
# ANOMALY HIGHLIGHTING AND SEVERITY
# --------------------------------------------------

anomalies = df[
    df["Is_Anomaly"]
].copy()

# Severity score:
# Growth threshold = 25%
# Rolling Z-score threshold = 2
#
# Higher scores indicate stronger anomalies.

anomalies["Anomaly_Strength"] = (
    (anomalies["Growth_Percentage"] / 25)
    *
    (anomalies["Rolling_Z_Score"] / 2)
)

anomaly_x = []
anomaly_y = []
anomaly_hover = []
anomaly_strength = []

for _, row in anomalies.iterrows():

    category = row["Category_Display"]
    month = row["Month"]

    if (
        category not in pivot.columns
        or month not in pivot.index
    ):
        continue

    if is_growth:

        y_position = row["Growth_Percentage"]

    else:

        y_position = (
            stacked_positions.loc[month, category]
        )

    anomaly_x.append(month)
    anomaly_y.append(y_position)

    anomaly_strength.append(
        row["Anomaly_Strength"]
    )

    anomaly_hover.append(
        f"<b>Anomalous Period: {category}</b><br>"
        f"Month: {month:%b %Y}<br>"
        f"Growth: {row['Growth_Percentage']:.2f}%<br>"
        f"Rolling Z-score: "
        f"{row['Rolling_Z_Score']:.2f}<br>"
        f"Anomaly Strength: "
        f"{row['Anomaly_Strength']:.2f}"
    )

# --------------------------------------------------
# ANOMALY MARKERS WITH COLOUR INTENSITY
# --------------------------------------------------

if anomaly_x:

    min_strength = min(anomaly_strength)
    max_strength = max(anomaly_strength)

    # Prevent identical colour-scale limits
    if min_strength == max_strength:
        max_strength = min_strength + 1

    fig.add_trace(
        go.Scatter(
            x=anomaly_x,
            y=anomaly_y,
            mode="markers+text",
            name="Anomalies",
            text=["⚠"] * len(anomaly_x),
            textposition="top center",
            marker=dict(
                size=16,
                color=anomaly_strength,
                colorscale="Reds",
                cmin=min_strength,
                cmax=max_strength,
                showscale=True,
                colorbar=dict(
                    title="Anomaly<br>Strength"
                ),
                symbol="diamond",
                line=dict(
                    color="white",
                    width=1.5
                )
            ),
            customdata=anomaly_hover,
            hovertemplate=(
                "%{customdata}<extra></extra>"
            )
        )
    )

# --------------------------------------------------
# CHART LAYOUT
# --------------------------------------------------

fig.update_layout(
    title=(
        f"Interactive Streamgraph - "
        f"{selected_metric}"
    ),
    xaxis_title="Month",
    yaxis_title=selected_metric,
    template="plotly_white",
    hovermode="x unified",
    height=700,
    legend_title="App Categories",
    margin=dict(
        l=50,
        r=40,
        t=80,
        b=60
    )
)

# --------------------------------------------------
# DISPLAY CHART
# --------------------------------------------------

st.plotly_chart(
    fig,
    use_container_width=True
)

# --------------------------------------------------
# ANOMALY DETAILS
# --------------------------------------------------

st.subheader("Detected Anomalies")

if not anomalies.empty:

    anomaly_display = anomalies[
        [
            "Category_Display",
            "Month",
            "Monthly_Installs",
            "Growth_Percentage",
            "Rolling_Z_Score",
            "Anomaly_Strength"
        ]
    ].copy()

    anomaly_display["Month"] = (
        anomaly_display["Month"]
        .dt.strftime("%b %Y")
    )

    anomaly_display = anomaly_display.rename(
        columns={
            "Category_Display": "Category",
            "Monthly_Installs": "Monthly Installs",
            "Growth_Percentage": "Growth (%)",
            "Rolling_Z_Score": "Rolling Z-Score",
            "Anomaly_Strength": "Anomaly Strength"
        }
    )

    st.dataframe(
        anomaly_display,
        use_container_width=True,
        hide_index=True
    )

else:

    st.write(
        "No anomalous periods detected."
    )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.caption(
    "Access permitted daily from "
    "4:00 PM to 6:00 PM IST."
)
