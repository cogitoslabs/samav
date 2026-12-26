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
    "Select **01 DEAP Inspector**, **02 Split Auditor**, **03 Leakage Audit**, "
    "**04 Classical Baselines**, **05 Compute Launcher**, **06 EEG Embeddings**, "
    "**07 PPG Embeddings**, or **08 Baseline Normalization** "
    "from the sidebar to inspect canonical DEAP data, leak-free evaluation splits, "
    "Track A vs. Track B leakage verification, R1.1 classical EEG & peripheral baselines, "
    "R1.2 hybrid ephemeral GPU compute, frozen EEG/PPG foundation embeddings, "
    "and per-subject baseline normalization."
)
