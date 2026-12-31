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
    "**07 PPG Embeddings**, **08 Baseline Normalization**, **09 Teacher Training**, "
    "**10 Gate 1 Evaluation**, **11 EDA Integration**, **12 DENS Inspector**, "
    "**13 Cross-Dataset Validation**, **14 Identity Probe Audit**, or "
    "**15 Gate 1 Freeze** "
    "from the sidebar to inspect canonical DEAP/DENS data, leak-free evaluation splits, "
    "Track A vs. Track B leakage verification, R1.1 classical EEG & peripheral baselines, "
    "R1.2 hybrid ephemeral GPU compute, frozen EEG/PPG/EDA foundation embeddings, "
    "per-subject baseline normalization, Multimodal/Full-Multimodal/EEG-Only Teacher training, "
    "paired subject-level bootstrap CI & DEAP concordance evaluation, "
    "trial-disjoint subject-identity linear probe suppression audits, "
    "and the unified Phase 1 Gate 1 Go/No-Go & @champion Teacher Freeze bundle."
)
