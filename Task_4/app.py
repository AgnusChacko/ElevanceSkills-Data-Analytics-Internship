
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from datetime import datetime, time
from zoneinfo import ZoneInfo

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Task 4: Interactive Calendar Heatmap",
    layout="wide"
)

st.title("Task 4: Interactive Calendar Heatmap")

# --------------------------------------------------
# TIME RESTRICTION: 6 PM TO 9 PM IST
# --------------------------------------------------

ist = ZoneInfo("Asia/Kolkata")
current_time = datetime.now(ist).time()

start_time = time(18, 0)
end_time = time(21, 0)

if not (start_time <= current_time < end_time):
    st.warning(
        "This dashboard is available only between "
        "6:00 PM and 9:00 PM IST."
    )
    st.stop()

# --------------------------------------------------
# LOAD PROCESSED DATA
# --------------------------------------------------

data_file = Path(__file__).parent / "Task_4_Heatmap_Data.csv"

if not data_file.exists():
    st.error("Processed dataset not found.")
    st.stop()

df = pd.read_csv(data_file)

df["Month"] = pd.to_datetime(df["Month"])

# --------------------------------------------------
# CATEGORY SELECTOR
# --------------------------------------------------

categories = df["Category"].drop_duplicates().tolist()

category_options = (
    df[["Category", "Category_Display"]]
    .drop_duplicates()
    .set_index("Category")["Category_Display"]
    .to_dict()
)

selected_category = st.selectbox(
    "Select App Category",
    categories,
    format_func=lambda x: category_options[x]
)

category_df = df[
    df["Category"] == selected_category
].sort_values("Month")

# --------------------------------------------------
# CREATE INTERACTIVE HEATMAP
# --------------------------------------------------

month_labels = category_df["Month"].dt.strftime("%b %Y")

custom_data = category_df[
    [
        "Growth_Display",
        "Rolling_3M_Avg",
        "Reviews",
        "Forecast_Status",
        "High_Growth"
    ]
].to_numpy()

cell_text = [
    "HIGH GROWTH" if value else ""
    for value in category_df["High_Growth"]
]

fig = go.Figure(
    data=go.Heatmap(
        x=month_labels,
        y=[category_options[selected_category]],
        z=[category_df["Installs"].tolist()],
        customdata=[custom_data.tolist()],
        text=[cell_text],
        texttemplate="%{text}",
        colorscale="YlOrRd",
        colorbar=dict(title="Installs"),
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Month: %{x}<br>"
            "Installs: %{z:,.0f}<br>"
            "Growth: %{customdata[0]}<br>"
            "3-Month Rolling Average: %{customdata[1]:,.0f}<br>"
            "Reviews: %{customdata[2]:,.0f}<br>"
            "Forecast Status: %{customdata[3]}<br>"
            "High Growth: %{customdata[4]}"
            "<extra></extra>"
        )
    )
)

fig.update_layout(
    title=f"Monthly Install Heatmap - {category_options[selected_category]}",
    xaxis_title="Month",
    yaxis_title="Category",
    height=450,
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "High-growth months are highlighted when month-over-month "
    "growth exceeds 20%. Forecast values are based on a "
    "three-month moving average."
)
