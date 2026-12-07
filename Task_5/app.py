
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, time
from zoneinfo import ZoneInfo

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from plotly.colors import sample_colorscale
from scipy.spatial import cKDTree


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Task 5 - Hexbin Density Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("Task 5: Interactive Hexbin Density Analysis")


# --------------------------------------------------
# 2. IST TIME RESTRICTION
# --------------------------------------------------

def is_access_allowed():

    current_time = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).time().replace(tzinfo=None)

    return time(17, 0) <= current_time < time(19, 0)


if not is_access_allowed():

    st.warning(
        "This dashboard is available only between "
        "5:00 PM and 7:00 PM IST."
    )

    st.stop()


# --------------------------------------------------
# 3. LOAD CLEANED DATA
# --------------------------------------------------

BASE_DIR = Path(__file__).parent

DATA_PATH = (
    BASE_DIR / "output" / "Task_5_Filtered_Data.csv"
)

if not DATA_PATH.exists():

    st.error("Cleaned dataset not found.")
    st.stop()

df = pd.read_csv(DATA_PATH)

plot_df = df[
    ["App", "Category", "Size_MB", "Rating", "Installs"]
].copy()

plot_df["Size_MB"] = pd.to_numeric(
    plot_df["Size_MB"], errors="coerce"
)

plot_df["Rating"] = pd.to_numeric(
    plot_df["Rating"], errors="coerce"
)

plot_df["Installs"] = pd.to_numeric(
    plot_df["Installs"], errors="coerce"
)

plot_df = plot_df.dropna(
    subset=["Size_MB", "Rating", "Installs"]
).reset_index(drop=True)

plot_df["Is_Game"] = plot_df["Category"].eq("GAME")


# --------------------------------------------------
# 4. CATEGORY TRANSLATIONS
# --------------------------------------------------

category_translations = {
    "BEAUTY": "सुंदरता",
    "BUSINESS": "வணிகம்",
    "DATING": "Partnersuche"
}

plot_df["Category_Display"] = (
    plot_df["Category"]
    .map(category_translations)
    .fillna(plot_df["Category"])
)


# --------------------------------------------------
# 5. NORMALIZE SIZE AND RATING
# --------------------------------------------------

x_min = plot_df["Size_MB"].min()
x_max = plot_df["Size_MB"].max()

y_min = plot_df["Rating"].min()
y_max = plot_df["Rating"].max()

if x_max == x_min or y_max == y_min:

    st.error("Insufficient variation to create the hexbin chart.")
    st.stop()

plot_df["x_norm"] = (
    (plot_df["Size_MB"] - x_min) / (x_max - x_min)
)

plot_df["y_norm"] = (
    (plot_df["Rating"] - y_min) / (y_max - y_min)
)


# --------------------------------------------------
# 6. CREATE HEXAGONAL BINS
# --------------------------------------------------

hex_radius = 0.18

centres = []

for q in range(-5, 6):

    for r in range(-5, 6):

        x_center = np.sqrt(3) * hex_radius * (
            q + r / 2
        )

        y_center = 1.5 * hex_radius * r

        centres.append([x_center, y_center])

centres = np.array(centres)

tree = cKDTree(centres)

distances, bin_indices = tree.query(
    plot_df[["x_norm", "y_norm"]].to_numpy()
)

plot_df["bin_id"] = bin_indices

hexbin_df = (
    plot_df.groupby("bin_id")
    .agg(
        Average_Installs=("Installs", "mean"),
        App_Count=("App", "count")
    )
    .reset_index()
)

hexbin_df["x_center"] = centres[
    hexbin_df["bin_id"], 0
]

hexbin_df["y_center"] = centres[
    hexbin_df["bin_id"], 1
]


# --------------------------------------------------
# 7. CATEGORY-WISE IQR OUTLIER ANALYSIS
# --------------------------------------------------

outlier_df = plot_df.copy()

outlier_df["Size_Outlier"] = False
outlier_df["Rating_Outlier"] = False

for category, group in outlier_df.groupby("Category"):

    for column, flag_column in [
        ("Size_MB", "Size_Outlier"),
        ("Rating", "Rating_Outlier")
    ]:

        q1 = group[column].quantile(0.25)
        q3 = group[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        mask = (
            (outlier_df["Category"] == category) &
            (
                (outlier_df[column] < lower_bound) |
                (outlier_df[column] > upper_bound)
            )
        )

        outlier_df.loc[mask, flag_column] = True

outlier_df["Is_Outlier"] = (
    outlier_df["Size_Outlier"] |
    outlier_df["Rating_Outlier"]
)


# --------------------------------------------------
# 8. CREATE INTERACTIVE FIGURE
# --------------------------------------------------

fig = make_subplots(
    rows=2,
    cols=2,
    specs=[
        [{"type": "xy"}, None],
        [{"type": "xy"}, {"type": "xy"}]
    ],
    column_widths=[0.80, 0.20],
    row_heights=[0.22, 0.78],
    horizontal_spacing=0.04,
    vertical_spacing=0.04
)

angles = np.linspace(
    np.pi / 6,
    2 * np.pi + np.pi / 6,
    7
)[:-1]

install_min = hexbin_df["Average_Installs"].min()
install_max = hexbin_df["Average_Installs"].max()

# Draw hexagonal regions
for _, cell in hexbin_df.iterrows():

    cx = cell["x_center"]
    cy = cell["y_center"]

    x_vertices = (
        cx + hex_radius * np.cos(angles)
    )

    y_vertices = (
        cy + hex_radius * np.sin(angles)
    )

    if install_max == install_min:
        color_value = 0.5
    else:
        color_value = (
            (cell["Average_Installs"] - install_min) /
            (install_max - install_min)
        )

    hex_color = sample_colorscale(
        "Viridis", [color_value]
    )[0]

    fig.add_trace(
        go.Scatter(
            x=list(x_vertices) + [x_vertices[0]],
            y=list(y_vertices) + [y_vertices[0]],
            mode="lines",
            fill="toself",
            fillcolor=hex_color,
            line=dict(color="white", width=1.5),
            showlegend=False,
            hovertemplate=(
                "Average Installs: %{customdata[0]:,.0f}"
                "<br>App Count: %{customdata[1]}"
                "<extra>Hexagonal Region</extra>"
            ),
            customdata=[[
                cell["Average_Installs"],
                cell["App_Count"]
            ]] * 7
        ),
        row=2,
        col=1
    )


# --------------------------------------------------
# 9. APP POINTS
# --------------------------------------------------

for game_status, color, label in [
    (False, "lightgrey", "Non-Game Apps"),
    (True, "hotpink", "Game Apps")
]:

    group = plot_df[
        plot_df["Is_Game"] == game_status
    ]

    fig.add_trace(
        go.Scatter(
            x=group["x_norm"],
            y=group["y_norm"],
            mode="markers",
            name=label,
            marker=dict(
                color=color,
                size=9,
                line=dict(color="black", width=0.5)
            ),
            customdata=group[
                [
                    "App",
                    "Category_Display",
                    "Size_MB",
                    "Rating",
                    "Installs"
                ]
            ].to_numpy(),
            hovertemplate=(
                "<b>%{customdata[0]}</b>"
                "<br>Category: %{customdata[1]}"
                "<br>Size: %{customdata[2]:.2f} MB"
                "<br>Rating: %{customdata[3]:.2f}"
                "<br>Installs: %{customdata[4]:,.0f}"
                "<extra></extra>"
            )
        ),
        row=2,
        col=1
    )


# --------------------------------------------------
# 10. OUTLIER OVERLAY
# --------------------------------------------------

outliers = outlier_df[
    outlier_df["Is_Outlier"]
]

if not outliers.empty:

    fig.add_trace(
        go.Scatter(
            x=outliers["x_norm"],
            y=outliers["y_norm"],
            mode="markers+text",
            name="IQR Outliers",
            text=outliers["App"],
            textposition="top center",
            marker=dict(
                color="red",
                size=13,
                symbol="diamond",
                line=dict(color="black", width=1)
            ),
            hovertemplate=(
                "<b>%{customdata[0]}</b>"
                "<br>Category: %{customdata[1]}"
                "<extra>IQR Outlier</extra>"
            ),
            customdata=outliers[
                ["App", "Category_Display"]
            ].to_numpy()
        ),
        row=2,
        col=1
    )


# --------------------------------------------------
# 11. MARGINAL DISTRIBUTIONS
# --------------------------------------------------

fig.add_trace(
    go.Histogram(
        x=plot_df["x_norm"],
        marker_color="steelblue",
        name="App Size Distribution",
        showlegend=False
    ),
    row=1,
    col=1
)

fig.add_trace(
    go.Histogram(
        y=plot_df["y_norm"],
        marker_color="steelblue",
        name="Rating Distribution",
        showlegend=False
    ),
    row=2,
    col=2
)


# --------------------------------------------------
# 12. COLOR SCALE
# --------------------------------------------------

fig.add_trace(
    go.Scatter(
        x=[None],
        y=[None],
        mode="markers",
        marker=dict(
            size=0.1,
            color=[install_min],
            colorscale="Viridis",
            cmin=install_min,
            cmax=install_max,
            showscale=True,
            colorbar=dict(
                title="Average<br>Installs",
                x=1.02,
                y=0.78,
                len=0.78
            )
        ),
        showlegend=False,
        hoverinfo="skip"
    ),
    row=2,
    col=1
)


# --------------------------------------------------
# 13. AXES AND LAYOUT
# --------------------------------------------------

x_ticks = np.linspace(0, 1, 6)
y_ticks = np.linspace(0, 1, 6)

fig.update_xaxes(
    tickvals=x_ticks,
    ticktext=[
        f"{x_min + v * (x_max - x_min):.0f}"
        for v in x_ticks
    ],
    title_text="App Size (MB)",
    row=2,
    col=1
)

fig.update_yaxes(
    tickvals=y_ticks,
    ticktext=[
        f"{y_min + v * (y_max - y_min):.1f}"
        for v in y_ticks
    ],
    title_text="Rating",
    row=2,
    col=1
)

fig.update_layout(
    title="Task 5: Interactive Hexbin Density Analysis",
    height=800,
    template="plotly_white",
    hovermode="closest",
    bargap=0.05,
    legend=dict(
        orientation="h",
        y=-0.16
    )
)

fig.update_xaxes(
    showticklabels=False,
    row=1,
    col=1
)

fig.update_yaxes(
    showticklabels=False,
    row=2,
    col=2
)


# --------------------------------------------------
# 14. DISPLAY DASHBOARD
# --------------------------------------------------

st.success("Dashboard access granted.")

col1, col2, col3 = st.columns(3)

col1.metric("Total Apps", len(plot_df))

col2.metric(
    "Game Apps",
    int(plot_df["Is_Game"].sum())
)

col3.metric(
    "IQR Outliers",
    int(outliers["App"].nunique())
)

st.plotly_chart(
    fig,
    use_container_width=True
)

st.subheader("Category-wise App Count")

st.dataframe(
    plot_df["Category_Display"]
    .value_counts()
    .rename_axis("Category")
    .reset_index(name="App Count"),
    use_container_width=True
)
