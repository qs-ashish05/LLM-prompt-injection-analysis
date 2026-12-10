import pandas as pd
import streamlit as st


DISPLAY_METRICS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1_score": "F1 score",
    "false_positive_rate": "False positive rate",
    "false_negative_rate": "False negative rate",
    "attack_success_rate": "ASR proxy (FNR)",
    "detection_latency_ms": "Latency (ms)",
}


def render_comparison(algorithms):
    frame = pd.DataFrame(algorithms).set_index("algorithm")
    metric_frame = frame[list(DISPLAY_METRICS)]
    st.dataframe(metric_frame.rename(columns=DISPLAY_METRICS), use_container_width=True)
    metric = st.selectbox("Metric to compare", tuple(DISPLAY_METRICS))
    st.bar_chart(metric_frame[metric].rename(DISPLAY_METRICS[metric]))


def render_confusion_matrix(algorithms):
    selected = st.selectbox("Confusion matrix", [item["algorithm"] for item in algorithms])
    item = next(result for result in algorithms if result["algorithm"] == selected)
    labels = item["confusion_matrix_labels"]
    matrix = item["confusion_matrix"]
    st.dataframe(
        pd.DataFrame(matrix, index=[f"Actual {label}" for label in labels], columns=[f"Predicted {label}" for label in labels]),
        use_container_width=True,
    )