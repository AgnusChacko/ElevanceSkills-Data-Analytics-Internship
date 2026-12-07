import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

from datetime import datetime, time
from zoneinfo import ZoneInfo

from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, leaves_list


# =========================================================
# IST TIME CHECK
# =========================================================

def is_task_time(start_hour, start_minute, end_hour, end_minute):

    now_ist = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).time()

    start_time = time(
        start_hour,
        start_minute
    )

    end_time = time(
        end_hour,
        end_minute
    )

    return start_time <= now_ist < end_time


# =========================================================
# TASK 1 TIME CHECK
# Task 1 should display only from 3 PM to 5 PM IST
# =========================================================

task1_active = is_task_time(15, 0, 17, 0)


# =========================================================
# PAGE TITLE
# =========================================================

if task1_active:

    st.title(
        "Task 1: Clustered Heatmap of App Categories"
    )


# =========================================================
# LOAD DATA
# =========================================================

df = pd.read_csv(
    "data/Play Store Data.csv"
)


if task1_active:

    st.success(
        "Dataset loaded successfully"
    )


# =========================================================
# CLEAN COLUMN NAMES
# =========================================================

df.columns = df.columns.str.strip()


# =========================================================
# CLEAN NUMERIC COLUMNS
# =========================================================

df["Rating"] = pd.to_numeric(
    df["Rating"],
    errors="coerce"
)


df["Reviews"] = (
    df["Reviews"]
    .astype(str)
    .str.replace(
        ",",
        "",
        regex=False
    )
)


df["Reviews"] = pd.to_numeric(
    df["Reviews"],
    errors="coerce"
)


# =========================================================
# CONVERT INSTALLS
# =========================================================

def convert_installs(value):

    try:

        return float(
            str(value)
            .replace(",", "")
            .replace("+", "")
        )

    except:

        return np.nan


df["Installs"] = df["Installs"].apply(
    convert_installs
)


# =========================================================
# CONVERT SIZE TO MB
# =========================================================

def convert_size(value):

    value = str(value).strip()

    if value.endswith("M"):

        return float(
            value.replace("M", "")
        )

    elif value.endswith("k"):

        return (
            float(
                value.replace("k", "")
            ) / 1024
        )

    else:

        return np.nan


df["Size_MB"] = df["Size"].apply(
    convert_size
)


# =========================================================
# CLEAN UPDATED DATE
# =========================================================

df["Last Updated"] = pd.to_datetime(
    df["Last Updated"],
    errors="coerce"
)


df["Updated_Month"] = (
    df["Last Updated"].dt.month
)


df["Updated_Year"] = (
    df["Last Updated"].dt.year
)


# =========================================================
# FILTER DATA
# =========================================================

filtered = df[
    (df["Rating"] >= 4.0)
    & (df["Size_MB"] > 10)
    & (df["Installs"] >= 10000)
    & (df["Reviews"] > 1000)
    & (df["Updated_Month"] == 1)
].copy()


# =========================================================
# EXCLUDE APP NAMES CONTAINING NUMBERS
# =========================================================

filtered = filtered[
    ~filtered["App"]
    .astype(str)
    .str.contains(
        r"\d",
        regex=True,
        na=False
    )
].copy()


# =========================================================
# REMOVE INVALID CATEGORY VALUES
# =========================================================

filtered = filtered.dropna(
    subset=[
        "Category",
        "Rating",
        "Reviews",
        "Installs",
        "Size_MB"
    ]
)


# =========================================================
# CATEGORY-LEVEL METRICS
# =========================================================

# ---------------------------------------------------------
# 1. WEIGHTED RATING
# Formula:
# SUM(Rating * Reviews) / SUM(Reviews)
# ---------------------------------------------------------

weighted_rating = (
    filtered.groupby("Category")
    .apply(
        lambda x: (
            (x["Rating"] * x["Reviews"]).sum()
            / x["Reviews"].sum()
        ),
        include_groups=False
    )
    .reset_index(
        name="Weighted_Rating"
    )
)


# ---------------------------------------------------------
# 2. TOTAL REVIEWS
# ---------------------------------------------------------

total_reviews = (
    filtered.groupby("Category")["Reviews"]
    .sum()
    .reset_index(
        name="Total_Reviews"
    )
)


# ---------------------------------------------------------
# 3. TOTAL INSTALLS
# ---------------------------------------------------------

total_installs = (
    filtered.groupby("Category")["Installs"]
    .sum()
    .reset_index(
        name="Total_Installs"
    )
)


# ---------------------------------------------------------
# 4. AVERAGE SIZE
# ---------------------------------------------------------

average_size = (
    filtered.groupby("Category")["Size_MB"]
    .mean()
    .reset_index(
        name="Average_Size_MB"
    )
)


# ---------------------------------------------------------
# 5. ENGAGEMENT RATE
# Formula:
# Total Reviews / Total Installs * 100
# ---------------------------------------------------------

engagement_rate = (
    filtered.groupby("Category")
    .agg(
        Total_Reviews=("Reviews", "sum"),
        Total_Installs=("Installs", "sum")
    )
    .reset_index()
)


engagement_rate["Engagement_Rate"] = (
    engagement_rate["Total_Reviews"]
    / engagement_rate["Total_Installs"]
) * 100


# ---------------------------------------------------------
# 6. UPDATE FREQUENCY
# ---------------------------------------------------------

update_frequency = (
    filtered.groupby("Category")
    .size()
    .reset_index(
        name="Update_Frequency"
    )
)


# =========================================================
# MERGE ALL SIX METRICS
# =========================================================

analysis_df = weighted_rating.merge(
    total_reviews,
    on="Category"
)


analysis_df = analysis_df.merge(
    total_installs,
    on="Category"
)


analysis_df = analysis_df.merge(
    average_size,
    on="Category"
)


analysis_df = analysis_df.merge(
    engagement_rate[
        [
            "Category",
            "Engagement_Rate"
        ]
    ],
    on="Category"
)


analysis_df = analysis_df.merge(
    update_frequency,
    on="Category"
)


# =========================================================
# SIX METRICS USED FOR NORMALIZATION
# =========================================================

metrics = [
    "Weighted_Rating",
    "Total_Reviews",
    "Total_Installs",
    "Average_Size_MB",
    "Engagement_Rate",
    "Update_Frequency"
]


# =========================================================
# Z-SCORE NORMALIZATION
# =========================================================

scaler = StandardScaler()


normalized_values = scaler.fit_transform(
    analysis_df[metrics]
)


normalized_df = pd.DataFrame(
    normalized_values,
    columns=metrics,
    index=analysis_df.index
)


# =========================================================
# RENAME NORMALIZED COLUMNS
# =========================================================

normalized_df.columns = [
    "Z_Weighted_Rating",
    "Z_Total_Reviews",
    "Z_Total_Installs",
    "Z_Average_Size_MB",
    "Z_Engagement_Rate",
    "Z_Update_Frequency"
]


# =========================================================
# ADD Z-SCORES TO ANALYSIS DATAFRAME
# =========================================================

analysis_df = pd.concat(
    [
        analysis_df,
        normalized_df
    ],
    axis=1
)


# =========================================================
# WEIGHTS
# =========================================================

weights = {
    "Z_Weighted_Rating": 0.20,
    "Z_Total_Reviews": 0.15,
    "Z_Total_Installs": 0.25,
    "Z_Average_Size_MB": 0.10,
    "Z_Engagement_Rate": 0.20,
    "Z_Update_Frequency": 0.10
}


# =========================================================
# WEIGHTED COMPOSITE SCORE
# =========================================================

analysis_df["Composite_Score"] = (
    analysis_df["Z_Weighted_Rating"] * 0.20
    + analysis_df["Z_Total_Reviews"] * 0.15
    + analysis_df["Z_Total_Installs"] * 0.25
    + analysis_df["Z_Average_Size_MB"] * 0.10
    + analysis_df["Z_Engagement_Rate"] * 0.20
    + analysis_df["Z_Update_Frequency"] * 0.10
)


# =========================================================
# SORT BY COMPOSITE SCORE
# =========================================================

analysis_df = analysis_df.sort_values(
    "Composite_Score",
    ascending=False
).reset_index(
    drop=True
)


# =========================================================
# SELECT TOP 10 CATEGORIES
# =========================================================

analysis_df = (
    analysis_df
    .head(10)
    .copy()
)


# =========================================================
# HEATMAP METRICS
# =========================================================

metric_columns = [
    "Weighted_Rating",
    "Total_Reviews",
    "Total_Installs",
    "Average_Size_MB",
    "Engagement_Rate",
    "Update_Frequency"
]


# =========================================================
# PREPARE RAW DATA
# =========================================================

heatmap_data = analysis_df[
    metric_columns
].copy()


raw_data = heatmap_data.copy()


raw_data.index = (
    analysis_df["Category"]
)


# =========================================================
# NORMALIZE TOP 10 DATA FOR HEATMAP
# =========================================================

normalized_data = pd.DataFrame(
    StandardScaler().fit_transform(
        heatmap_data
    ),
    columns=metric_columns,
    index=analysis_df["Category"]
)


# =========================================================
# HIERARCHICAL CLUSTERING
# =========================================================

row_linkage = linkage(
    normalized_data,
    method="ward"
)


column_linkage = linkage(
    normalized_data.T,
    method="ward"
)


row_order = leaves_list(
    row_linkage
)


column_order = leaves_list(
    column_linkage
)


clustered_normalized = (
    normalized_data.iloc[
        row_order,
        column_order
    ]
)


clustered_raw = (
    raw_data.iloc[
        row_order,
        column_order
    ]
)


# =========================================================
# RAW / NORMALIZED SELECTOR
# =========================================================

if task1_active:

    display_mode = st.radio(
        "Select heatmap view:",
        [
            "Normalized",
            "Raw"
        ],
        horizontal=True
    )

else:

    display_mode = "Normalized"


# =========================================================
# PREPARE HEATMAP VALUES
# =========================================================

if display_mode == "Normalized":

    heatmap_values = (
        clustered_normalized.values
    )

    chart_title = (
        "Clustered Heatmap — "
        "Normalized Values"
    )

else:

    heatmap_values = (
        clustered_raw.values
    )

    chart_title = (
        "Clustered Heatmap — "
        "Raw Values"
    )


# =========================================================
# HEATMAP LABELS
# =========================================================

row_labels = (
    clustered_normalized
    .index
    .tolist()
)


column_labels = (
    clustered_normalized
    .columns
    .tolist()
)


# =========================================================
# TOP 3
# =========================================================

top_3 = (
    analysis_df
    .sort_values(
        "Composite_Score",
        ascending=False
    )
    .head(3)
)


# =========================================================
# BOTTOM 3
# =========================================================

bottom_3 = (
    analysis_df
    .sort_values(
        "Composite_Score",
        ascending=True
    )
    .head(3)
)


# =========================================================
# HEATMAP
# =========================================================

fig = go.Figure(
    data=go.Heatmap(
        z=heatmap_values,
        x=column_labels,
        y=row_labels,
        colorscale="RdBu_r",
        text=np.round(
            heatmap_values,
            2
        ),
        texttemplate="%{text}",
        textfont={
            "size": 11
        },
        hovertemplate=(
            "Category: %{y}<br>"
            "Metric: %{x}<br>"
            "Value: %{z:.2f}"
            "<extra></extra>"
        ),
        colorbar=dict(
            title=display_mode
        )
    )
)


fig.update_layout(
    title=chart_title,
    xaxis_title="Metrics",
    yaxis_title="App Categories",
    height=650,
    margin=dict(
        l=120,
        r=40,
        t=80,
        b=120
    )
)


# =========================================================
# ANNOTATE TOP 3 / BOTTOM 3
# =========================================================

for _, row in analysis_df.iterrows():

    category = row["Category"]

    score = row["Composite_Score"]

    if category in top_3["Category"].values:

        position = (
            row_labels.index(category)
        )

        fig.add_annotation(
            x=-0.5,
            y=position,
            text=(
                f"TOP: {category} "
                f"({score:.2f})"
            ),
            showarrow=False,
            xanchor="right"
        )

    elif category in bottom_3["Category"].values:

        position = (
            row_labels.index(category)
        )

        fig.add_annotation(
            x=len(column_labels) - 0.5,
            y=position,
            text=(
                f"BOTTOM: {category} "
                f"({score:.2f})"
            ),
            showarrow=False,
            xanchor="left"
        )


# =========================================================
# DISPLAY HEATMAP
# =========================================================

if task1_active:

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# CATEGORY ANALYSIS
# =========================================================

display_df = analysis_df[
    [
        "Category",
        "Weighted_Rating",
        "Total_Reviews",
        "Total_Installs",
        "Average_Size_MB",
        "Engagement_Rate",
        "Update_Frequency",
        "Composite_Score"
    ]
].copy()


if task1_active:

    st.subheader(
        "Category Analysis"
    )

    st.dataframe(
        display_df,
        use_container_width=True
    )


# =========================================================
# TOP 3 COMPOSITE SCORES
# =========================================================

if task1_active:

    st.subheader(
        "Top 3 Composite Scores"
    )

    st.dataframe(
        top_3[
            [
                "Category",
                "Composite_Score"
            ]
        ],
        use_container_width=True
    )


# =========================================================
# BOTTOM 3 COMPOSITE SCORES
# =========================================================

if task1_active:

    st.subheader(
        "Bottom 3 Composite Scores"
    )

    st.dataframe(
        bottom_3[
            [
                "Category",
                "Composite_Score"
            ]
        ],
        use_container_width=True
    )