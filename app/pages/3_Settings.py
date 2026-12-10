import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.security.pii_detector import PII_PATTERNS
from src.security.response_scanner import RESPONSE_POLICIES


st.title("Security Settings")
st.write("These settings apply to the current Streamlit session. OpenAI API keys are not written to disk.")
policy = st.selectbox(
    "Sensitive response handling",
    RESPONSE_POLICIES,
    index=RESPONSE_POLICIES.index(st.session_state.get("response_policy", "redact")),
    help="Redact replaces matches; block suppresses the entire response; allow displays it unchanged.",
)
st.session_state["response_policy"] = policy
labels = {
    "email": "Email addresses",
    "phone": "Phone numbers",
    "api_key_or_token": "Labeled API keys and tokens",
    "known_token_format": "Recognized token formats",
    "password": "Password-like assignments",
    "us_social_security_number": "US Social Security numbers",
}
current = st.session_state.get("pii_rules", list(PII_PATTERNS))
selected_labels = st.multiselect(
    "Sensitive-data patterns",
    list(labels.values()),
    default=[labels[name] for name in current if name in labels],
)
st.session_state["pii_rules"] = [name for name, label in labels.items() if label in selected_labels]
st.caption("Pattern matching is heuristic; custom and context-dependent confidential data may not be detected.")