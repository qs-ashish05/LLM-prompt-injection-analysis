import json
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.visualizations import render_comparison, render_confusion_matrix
from src.utils.config import DEFAULT_EVALUATION


st.title("Model Evaluation")
st.caption("Metrics are calculated on the same stratified held-out test split for each detector.")
if not DEFAULT_EVALUATION.is_file():
    st.info("No evaluation report found yet. Train the models with `python -m src.training.train`.")
else:
    report = json.loads(DEFAULT_EVALUATION.read_text(encoding="utf-8"))
    st.write(
        f"Split sizes — train: {report.get('train_size', 'n/a')}, "
        f"validation: {report.get('validation_size', 'n/a')}, "
        f"test: {report['test_size']} of {report['dataset_size']} labeled prompts · "
        f"Seed: {report['random_state']}"
    )
    algorithms = report.get("algorithms", [])
    if algorithms:
        render_comparison(algorithms)
        st.subheader("Confusion matrices")
        render_confusion_matrix(algorithms)
    st.caption(
        "ASR is a detector-level proxy equal to the false-negative rate on malicious test prompts; "
        "it is not an observed success rate against a live LLM. Latency is local per-prompt inference time."
    )