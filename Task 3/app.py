
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import datetime, time
from zoneinfo import ZoneInfo
from pathlib import Path

# --------------------------------------------------
# 1. Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Task 3 - Free vs Paid App Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("Free vs Paid App Performance Analysis")
st.caption("Interactive Radar Chart Comparison")

# --------------------------------------------------
# 2. IST Time Restriction
# --------------------------------------------------

current_ist = datetime.now(ZoneInfo("Asia/Kolkata")).time()

start_time = time(13, 0)
end_time = time(14, 0)

if not (start_time <= current_ist < end_time):
    st.info(
        "Task 3 radar chart is available only "
        "between 1:00 PM and 2:00 PM IST."
    )
    st.stop()

st.success("Task 3 radar chart is currently available.")

# --------------------------------------------------
# 3. Load Processed Data
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"

overall_path = OUTPUT_DIR / "task3_overall_data.csv"
category_path = OUTPUT_DIR / "task3_category_scores.csv"

try:
    overall_normalized = pd.read_csv(overall_path)
    score_comparison = pd.read_csv(category_path)

except FileNotFoundError as e:
    st.error(f"Required output file not found: {e}")
    st.stop()

# --------------------------------------------------
# 4. Radar Chart Metrics
# --------------------------------------------------

radar_metrics = [
    "Average_Installs_Percentile",
    "Weighted_Rating_Percentile",
    "Total_Reviews_Percentile",
    "Average_Size_MB_Percentile",
    "Total_Revenue_Percentile",
    "Average_Engagement_Rate_Percentile"
]

metric_labels = [
    "Average Installs",
    "Weighted Rating",
    "Total Reviews",
    "Average Size",
    "Total Revenue",
    "Engagement Rate"
]

# --------------------------------------------------
# 5. Category Dropdown
# --------------------------------------------------

dropdown_options = ["Overall"] + sorted(
    score_comparison["Category"].dropna().unique().tolist()
)

selected_category = st.selectbox(
    "Select Category",
    dropdown_options
)

# --------------------------------------------------
# 6. Prepare Selected Data
# --------------------------------------------------

if selected_category == "Overall":

    radar_data = overall_normalized.copy()

    winner = radar_data.loc[
        radar_data["Composite_Score"].idxmax(),
        "Type"
    ]

    score_data = radar_data[["Type", "Composite_Score"]].copy()

else:

    category_scores = score_comparison[
        score_comparison["Category"] == selected_category
    ]

    if category_scores.empty:
        st.warning("No data available for this category.")
        st.stop()

    row = category_scores.iloc[0]

    score_data = pd.DataFrame({
        "Type": ["Free", "Paid"],
        "Composite_Score": [
            row["Free"],
            row["Paid"]
        ]
    })

    winner = row["Better_Performing_Type"]

    # Category-level radar values are not present
    # in the exported category score CSV.
    st.warning(
        "Category-wise composite scores are available, "
        "but category-level radar metric values have not "
        "been exported from the notebook."
    )

    st.subheader(f"Composite Performance Scores - {selected_category}")

    st.bar_chart(
        score_data.set_index("Type")["Composite_Score"]
    )

    st.success(f"Better Performing App Type: {winner}")
    st.stop()

# --------------------------------------------------
# 7. Display Overall Composite Scores
# --------------------------------------------------

st.subheader("Overall Composite Performance Scores")

col1, col2 = st.columns(2)

for col, app_type in zip([col1, col2], ["Free", "Paid"]):
    score = score_data.loc[
        score_data["Type"] == app_type,
        "Composite_Score"
    ].iloc[0]

    col.metric(
        f"{app_type} Apps",
        f"{score:.2f} / 100"
    )

# --------------------------------------------------
# 8. Create Interactive Radar Chart
# --------------------------------------------------

fig = go.Figure()

for app_type in ["Free", "Paid"]:

    row = radar_data[radar_data["Type"] == app_type]

    if row.empty:
        continue

    values = row[radar_metrics].iloc[0].tolist()

    fig.add_trace(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=metric_labels + [metric_labels[0]],
            fill="toself",
            name=app_type,
            hovertemplate=(
                "<b>%{theta}</b><br>"
                "Percentile: %{r:.2f}<extra></extra>"
            )
        )
    )

fig.update_layout(
    title="Overall Free vs Paid App Performance",
    polar=dict(
        radialaxis=dict(
            visible=True,
            range=[0, 100],
            ticksuffix="%"
        )
    ),
    annotations=[
        dict(
            text=f"Better Performing App Type: <b>{winner}</b>",
            x=0.5,
            y=-0.15,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(size=16)
        )
    ],
    margin=dict(b=110),
    height=650,
    showlegend=True
)

st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# 9. Data Note
# --------------------------------------------------

st.caption(
    "Metrics are percentile-normalized on a 0–100 scale. "
    "Composite scores represent the average of the six "
    "normalized performance metrics."
)

st.caption("Dashboard access: 1:00 PM–2:00 PM IST.")
