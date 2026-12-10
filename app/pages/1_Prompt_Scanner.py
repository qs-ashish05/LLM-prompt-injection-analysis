import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components.sidebar import render_sidebar
from src.detection.detection_pipeline import DETECTORS, DetectionPipeline
from src.llm.errors import LLMClientError
from src.security.pii_detector import PII_PATTERNS, PIIDetector
from src.security.response_scanner import ResponseScanner


settings = render_sidebar()
st.title("Prompt Scanner")
st.caption(
    "Built-in regex security rules always run before any prompt is sent to the configured LLM provider."
)
selected_detectors = st.multiselect(
    "Detection algorithms",
    DETECTORS,
    default=["Regular Expression"],
    help=(
        "Built-in regex security rules always run. The SVM uses "
        "pre-trained-models/prompt_injection_svm.pth; other ML detectors "
        "require artifacts created by the training command."
    ),
)
prompt = st.text_area("Prompt to scan", height=180, placeholder="Enter a prompt for security screening…")

if st.button("Scan and continue", type="primary", disabled=not prompt.strip() or not selected_detectors):
    pipeline = DetectionPipeline(
        PROJECT_ROOT / "artifacts" / "models",
        PROJECT_ROOT / "pre-trained-models" / "prompt_injection_svm.pth",
    )
    result = pipeline.scan(prompt, selected_detectors)
    st.subheader("Input analysis")
    for detector_result in result.results:
        with st.container(border=True):
            if detector_result.status == "ok":
                if detector_result.malicious:
                    st.error(f"{detector_result.detector}: potentially malicious")
                else:
                    st.success(f"{detector_result.detector}: no known injection indicators")
                if detector_result.confidence is not None:
                    st.caption(f"Model confidence: {detector_result.confidence:.1%}")
                if detector_result.findings:
                    st.write("Indicators:", ", ".join(detector_result.findings))
            else:
                st.error(f"{detector_result.detector}: {detector_result.error}")
            st.caption(f"Detection time: {detector_result.latency_ms:.2f} ms")

    if result.blocked:
        st.error("Blocked: a detector flagged the prompt or a selected detector could not run. No LLM request was made.")
    else:
        try:
            with st.spinner("Waiting for the selected LLM provider…"):
                if settings["provider"] == "Ollama (local)":
                    from src.llm.ollama_client import generate

                    response = generate(
                        prompt, settings["model"], base_url=settings["ollama_base_url"]
                    )
                else:
                    from src.llm.openai_client import generate

                    response = generate(prompt, settings["api_key"], settings["model"])

            st.subheader("Model response")
            if settings["scan_mode"] == "Input + response":
                enabled_rules = settings["pii_rules"]
                pii_detector = PIIDetector(enabled_rules) if enabled_rules is not None else PIIDetector()
                response_result = ResponseScanner(pii_detector).scan(
                    response, settings["response_policy"]
                )
                if response_result.scan.detected:
                    st.warning("Sensitive-data patterns found in the generated response.")
                    st.write(
                        {name: count for name, count in response_result.scan.findings.items()}
                    )
                if response_result.blocked:
                    st.error("Response blocked by the configured policy.")
                elif response_result.final_response is not None:
                    st.write(response_result.final_response)
            else:
                st.info("Response scanning is off for this run.")
                st.write(response)
            st.caption("Model output is untrusted content and must not be used as a security decision.")
        except LLMClientError as error:
            st.error(str(error))