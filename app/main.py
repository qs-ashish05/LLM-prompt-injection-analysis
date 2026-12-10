import streamlit as st


st.set_page_config(page_title="Prompt Security Lab", page_icon="🛡️", layout="wide")
st.title("LLM Prompt Injection Detection & Prevention")
st.write(
    "Scan untrusted prompts before they reach a language model, optionally inspect generated responses "
    "for sensitive data, and compare rule-based and traditional ML detectors."
)
st.warning(
    "Research prototype: pattern and ML screening can miss novel or obfuscated attacks and may flag benign text. "
    "Do not use it as the sole security boundary for sensitive workloads."
)
st.subheader("Get started")
st.markdown(
    "1. Open **Prompt Scanner** to run a selected detector before calling an LLM.\n"
    "2. Train the four ML models with `python -m src.training.train` or use regex detection without training.\n"
    "3. Open **Model Evaluation** to compare held-out metrics from the latest training run.\n"
    "4. Configure response PII rules and handling in **Settings**.\n"
    "5. Open **Alice vs Bob Security Game** for the separate, offline five-level simulation."
)