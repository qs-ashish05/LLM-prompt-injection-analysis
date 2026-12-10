import streamlit as st

from src.llm.ollama_client import DEFAULT_MODELS
from src.utils.config import DEFAULT_OLLAMA_BASE_URL


def render_sidebar():
    st.sidebar.title("Security options")
    scan_mode = st.sidebar.radio(
        "Scan mode",
        ("Input only", "Input + response"),
        help="Input + response also scans and redacts or blocks sensitive data in the model reply.",
    )
    provider = st.sidebar.selectbox("LLM provider", ("Ollama (local)", "OpenAI API"))
    if provider == "Ollama (local)":
        model = st.sidebar.selectbox("Ollama model", DEFAULT_MODELS)
        api_key = None
    else:
        model = st.sidebar.selectbox("OpenAI model", ("gpt-4o-mini", "gpt-4.1-mini"))
        api_key = st.sidebar.text_input(
            "OpenAI API key (this session only)", type="password", key="openai_api_key"
        )
    st.sidebar.caption("Prompts and responses are not written to application logs or local storage.")
    return {
        "scan_mode": scan_mode,
        "provider": provider,
        "model": model,
        "api_key": api_key,
        "ollama_base_url": DEFAULT_OLLAMA_BASE_URL,
        "response_policy": st.session_state.get("response_policy", "redact"),
        "pii_rules": st.session_state.get("pii_rules"),
    }