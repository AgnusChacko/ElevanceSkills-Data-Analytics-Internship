


import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path
from datetime import datetime, time
from zoneinfo import ZoneInfo


# --------------------------------------------------
# 1. STREAMLIT PAGE SETUP
# --------------------------------------------------

st.set_page_config(
    page_title="Task 2 - Hierarchical Sunburst",
    layout="wide"
)


# --------------------------------------------------
# 2. CHECK ALLOWED TIME: 6 PM TO 8 PM IST
# --------------------------------------------------

now_ist = datetime.now(
    ZoneInfo("Asia/Kolkata")
).time()

start_time = time(18, 0)
end_time = time(20, 0)

st.title("Task 2: Interactive Hierarchical Sunburst")

if not (start_time <= now_ist < end_time):

    st.info(
        "The Sunburst visualization is available only "
        "between 6:00 PM and 8:00 PM IST."
    )

    st.stop()


st.write(
    "Explore app installs by country, category, app type "
    "and rating band."
)


# --------------------------------------------------
# 3. LOAD DATASET
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "Play Store Data.csv"

if not DATA_PATH.exists():

    st.error(
        f"Dataset not found. Expected location: {DATA_PATH}"
    )

    st.stop()

df = pd.read_csv(DATA_PATH)

st.success("Dataset loaded successfully.")


# --------------------------------------------------
# 4. CLEAN REQUIRED COLUMNS
# --------------------------------------------------

df.columns = df.columns.str.strip()

df["Rating"] = pd.to_numeric(
    df["Rating"],
    errors="coerce"
)

df["Reviews"] = pd.to_numeric(
    df["Reviews"].astype(str).str.replace(
        ",", "", regex=False
    ),
    errors="coerce"
)

df["Installs"] = pd.to_numeric(
    df["Installs"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .str.replace("+", "", regex=False),
    errors="coerce"
)


def convert_size(value):

    value = str(value).strip()

    try:

        if value.endswith("M"):
            return float(value[:-1])

        elif value.endswith("k"):
            return float(value[:-1]) / 1024

    except ValueError:
        return np.nan

    return np.nan


df["Size_MB"] = df["Size"].apply(convert_size)


# --------------------------------------------------
# 5. APPLY TASK 2 FILTERS
# --------------------------------------------------

filtered = df[
    (df["Rating"] >= 4.0)
    & (df["Installs"] > 10000)
    & (df["Reviews"] > 1000)
    & (df["Size_MB"] >= 15)
    & (df["Size_MB"] <= 80)
].copy()


# Exclude app names containing numbers

filtered = filtered[
    ~filtered["App"].astype(str).str.contains(
        r"\d",
        regex=True,
        na=False
    )
].copy()


# Exclude categories beginning with A, C, G or S

filtered = filtered[
    ~filtered["Category"].astype(str).str.startswith(
        ("A", "C", "G", "S")
    )
].copy()


if filtered.empty:

    st.warning("No apps match the required filters.")

    st.stop()


# --------------------------------------------------
# 6. SELECT TOP FIVE CATEGORIES
# --------------------------------------------------

category_installs = (
    filtered.groupby("Category")["Installs"]
    .sum()
    .sort_values(ascending=False)
)

top_5_categories = (
    category_installs.head(5).index.tolist()
)

sunburst_df = filtered[
    filtered["Category"].isin(top_5_categories)
].copy()


# --------------------------------------------------
# 7. CREATE RATING BANDS
# --------------------------------------------------

def create_rating_band(rating):

    if 4.0 <= rating < 4.2:
        return "4.0–4.2"

    elif 4.2 <= rating < 4.5:
        return "4.2–4.5"

    elif 4.5 <= rating < 4.7:
        return "4.5–4.7"

    elif 4.7 <= rating <= 5.0:
        return "4.7–5.0"

    return np.nan


sunburst_df["Rating_Band"] = (
    sunburst_df["Rating"].apply(create_rating_band)
)

sunburst_df = sunburst_df.dropna(
    subset=["Rating_Band"]
).copy()

sunburst_df["Country"] = "Global"


# --------------------------------------------------
# 8. CALCULATE INSTALLS, REVIEWS AND WEIGHTED RATING
# --------------------------------------------------

sunburst_df["Rating_Review_Product"] = (
    sunburst_df["Rating"] * sunburst_df["Reviews"]
)

group_columns = [
    "Country",
    "Category",
    "Type",
    "Rating_Band"
]

sunburst_final = (
    sunburst_df.groupby(
        group_columns,
        as_index=False
    )
    .agg(
        Total_Installs=("Installs", "sum"),
        Total_Reviews=("Reviews", "sum"),
        Rating_Review_Sum=("Rating_Review_Product", "sum")
    )
)

sunburst_final["Weighted_Rating"] = (
    sunburst_final["Rating_Review_Sum"]
    / sunburst_final["Total_Reviews"]
)

sunburst_final = sunburst_final.drop(
    columns=["Rating_Review_Sum"]
)


# --------------------------------------------------
# 9. CATEGORY TRANSLATIONS
# --------------------------------------------------

category_translation = {
    "BUSINESS": "வணிகம்",
    "TRAVEL_AND_LOCAL": "Voyage et local",
    "PRODUCTIVITY": "Productividad"
}

sunburst_final["Category_Display"] = (
    sunburst_final["Category"]
    .map(category_translation)
    .fillna(sunburst_final["Category"])
)


# --------------------------------------------------
# 10. PARENT CONTRIBUTION PERCENTAGES
# --------------------------------------------------

type_total = (
    sunburst_final
    .groupby(
        ["Country", "Category", "Type"]
    )["Total_Installs"]
    .transform("sum")
)

sunburst_final["Parent_Percentage"] = (
    sunburst_final["Total_Installs"]
    / type_total * 100
)

category_total = (
    sunburst_final
    .groupby(
        ["Country", "Category"]
    )["Total_Installs"]
    .transform("sum")
)

sunburst_final["Type_Percentage"] = (
    sunburst_final["Total_Installs"]
    / category_total * 100
)

country_total = (
    sunburst_final
    .groupby("Country")["Total_Installs"]
    .transform("sum")
)

sunburst_final["Category_Percentage"] = (
    sunburst_final["Total_Installs"]
    / country_total * 100
)


# --------------------------------------------------
# 11. HIGHLIGHT RATING BANDS ABOVE 1M INSTALLS
# --------------------------------------------------

sunburst_final["Rating_Band_Display"] = np.where(
    sunburst_final["Total_Installs"] > 1_000_000,
    "★ " + sunburst_final["Rating_Band"],
    sunburst_final["Rating_Band"]
)


# --------------------------------------------------
# 12. CREATE INTERACTIVE SUNBURST
# --------------------------------------------------

fig = px.sunburst(
    sunburst_final,
    path=[
        "Country",
        "Category_Display",
        "Type",
        "Rating_Band_Display"
    ],
    values="Total_Installs",
    color="Weighted_Rating",
    color_continuous_scale="RdYlGn",
    custom_data=[
        "Total_Installs",
        "Weighted_Rating",
        "Total_Reviews",
        "Parent_Percentage",
        "Type_Percentage",
        "Category_Percentage"
    ],
    title="Task 2: Interactive Hierarchical Sunburst"
)

fig.update_traces(
    hovertemplate=(
        "<b>%{label}</b><br>"
        "Installs: %{customdata[0]:,.0f}<br>"
        "Weighted Rating: %{customdata[1]:.3f}<br>"
        "Reviews: %{customdata[2]:,.0f}<br>"
        "Parent Contribution: %{customdata[3]:.2f}%<br>"
        "Type Contribution: %{customdata[4]:.2f}%<br>"
        "Category Contribution: %{customdata[5]:.2f}%"
        "<extra></extra>"
    )
)

fig.update_layout(
    margin=dict(t=60, l=10, r=10, b=10),
    height=750
)


# --------------------------------------------------
# 13. DISPLAY RESULTS
# --------------------------------------------------

st.subheader("Eligible Categories")

st.write(", ".join(top_5_categories))

st.plotly_chart(
    fig,
    use_container_width=True
)
