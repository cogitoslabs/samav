"""SAMAV Workbench multi-page Streamlit entry point."""

import streamlit as st

st.set_page_config(
    page_title="SAMAV Workbench",
    page_icon="🧠",
    layout="wide",
)

st.title("SAMAV Workbench")
st.write(
    "Interactive inspection and verification suite for SAMAV Phase 1 multimodal datasets, "
    "splits, and evaluation artifacts."
)
st.info(
    "Select **01 DEAP Inspector**, **02 Split Auditor**, or **03 Leakage Audit** "
    "from the sidebar to inspect canonical DEAP data, leak-free evaluation splits, "
    "and Track A vs. Track B leakage verification."
)
