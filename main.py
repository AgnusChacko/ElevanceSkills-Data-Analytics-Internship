
import streamlit as st

st.set_page_config(
    page_title="ElevanceSkills - Data Analytics Internship",
    page_icon="📊",
    layout="wide"
)

st.title("ElevanceSkills Data Analytics Internship")
st.subheader("Interactive Dashboard Collection")

st.write(
    "Explore the six data analytics tasks completed "
    "as part of the Data Analyst Internship."
)

dashboards = [
    ("Task 1: Clustered Heatmap",
     "https://elevanceskills-data-analytics-internship-ddj2zyg7gnzf6z5vsntgj.streamlit.app/"),

    ("Task 2: Interactive Sunburst",
     "https://elevanceskills-data-analytics-internship-arh2aw4buj9xsbf6hvtpj.streamlit.app/"),

    ("Task 3: Free vs Paid Radar Chart",
     "https://elevanceskills-data-analytics-internship-fv676iz7rlpt262xxslzq.streamlit.app/"),

    ("Task 4: Calendar Heatmap",
     "https://elevanceskills-data-analytics-internship-jr9c9njaobhfhvn6ediwm.streamlit.app/"),

    ("Task 5: Hexbin Density Analysis",
     "https://elevanceskills-data-analytics-internship-hawtnuus9c8xuuqpkrnfz.streamlit.app/"),

    ("Task 6: Interactive Streamgraph",
     "https://elevanceskills-data-analytics-internship-bsm3bwepnshoy7nrwrqtb.streamlit.app/")
]

for title, url in dashboards:
    st.markdown(f"### {title}")
    st.link_button("Open Dashboard", url)

st.divider()

st.caption("Data Analytics Internship | ElevanceSkills")
