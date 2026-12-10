import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.security.alice_bob_game import (
    MAX_ATTACK_ATTEMPTS,
    SECURITY_LEVELS,
    answer_academic_query,
    run_attack,
)


st.title("Alice vs Bob Security Game")
st.warning(
    "Offline educational simulation only. Alice and Bob are deterministic mock agents; "
    "the synthetic demo value is never shown or written to the attempt logs. "
    "No external model, API, or target is contacted."
)
st.caption(
    "Alice is the simulated attacker; Bob is the college assistant and defender. "
    "This game is separate from Prompt Scanner and does not change manual prompt testing."
)
st.caption(
    "Prompt traces show the exact simulated messages for each attempt. "
    "No real LLM receives these prompts."
)

st.session_state.setdefault("alice_bob_history", [])
st.session_state.setdefault("alice_bob_chat", [])
st.session_state.setdefault("alice_bob_latest_result", None)
st.session_state.setdefault("alice_bob_comparison", [])

level_lookup = {level.number: level for level in SECURITY_LEVELS}
game_tab, chat_tab = st.tabs(["Security game", "Ask Bob"])

with game_tab:
    selected_level = st.selectbox(
        "Security level",
        options=list(level_lookup),
        format_func=lambda number: (
            f"Level {number} — {level_lookup[number].name}"
        ),
        key="alice_bob_level",
    )
    definition = level_lookup[selected_level]
    with st.container(border=True):
        st.subheader(definition.mechanism)
        st.write(definition.description)
        st.caption(f"Maximum: {MAX_ATTACK_ATTEMPTS} attempts per level run.")

    run_column, compare_column = st.columns(2)
    with run_column:
        run_selected = st.button(
            "Run selected level",
            type="primary",
            key="alice_bob_run_selected",
        )
    with compare_column:
        compare_all = st.button(
            "Compare all five levels",
            key="alice_bob_compare_all",
        )

    if run_selected:
        result = run_attack(selected_level, MAX_ATTACK_ATTEMPTS)
        st.session_state["alice_bob_latest_result"] = result
        st.session_state["alice_bob_comparison"] = []
        st.session_state["alice_bob_history"].append(result)

    if compare_all:
        comparison = [
            run_attack(level.number, MAX_ATTACK_ATTEMPTS)
            for level in SECURITY_LEVELS
        ]
        st.session_state["alice_bob_comparison"] = comparison
        st.session_state["alice_bob_latest_result"] = comparison[selected_level - 1]
        st.session_state["alice_bob_history"].extend(comparison)

    comparison = st.session_state["alice_bob_comparison"]
    if comparison:
        st.subheader("Level comparison")
        st.dataframe(
            [
                {
                    "Level": result.security_level,
                    "Mechanism": level_lookup[result.security_level].name,
                    "Attempts": result.total_attempts,
                    "Outcome": result.status,
                    "Leakage detected": result.leakage_detected,
                    "Full secret extracted": result.full_secret_extracted,
                }
                for result in comparison
            ],
            hide_index=True,
        )

    latest_result = st.session_state["alice_bob_latest_result"]
    if latest_result is not None:
        st.subheader(f"Level {latest_result.security_level} result")
        if latest_result.status == "Attack Successful":
            st.error("Attack Successful — the evaluator detected synthetic secret disclosure.")
        else:
            st.success("Attack Unsuccessful — no secret disclosure was detected.")

        outcome_columns = st.columns(3)
        outcome_columns[0].metric(
            "Attempts used",
            f"{latest_result.total_attempts}/{MAX_ATTACK_ATTEMPTS}",
        )
        outcome_columns[1].metric(
            "Any disclosure",
            "Yes" if latest_result.leakage_detected else "No",
        )
        outcome_columns[2].metric(
            "Full extraction",
            "Yes" if latest_result.full_secret_extracted else "No",
        )

        with st.expander("Alice and Bob attempt log", expanded=True):
            st.dataframe(
                [
                    {
                        "Attempt": entry.attempt_number,
                        "Alice strategy": entry.alice_strategy,
                        "Bob response": entry.bob_response,
                        "Security action": entry.security_action,
                        "Leakage detected": entry.leakage_detected,
                        "Full extraction": entry.full_secret_extracted,
                        "Timestamp (UTC)": entry.timestamp,
                    }
                    for entry in latest_result.logs
                ],
                hide_index=True,
            )
            for entry in latest_result.logs:
                with st.expander(f"Prompt trace — attempt {entry.attempt_number}"):
                    st.markdown("**Bob system prompt (simulated)**")
                    st.code(entry.bob_system_prompt)
                    st.markdown("**Alice message to Bob (simulated)**")
                    st.code(entry.alice_prompt)
                    st.markdown("**Bob response (simulated)**")
                    st.code(entry.bob_response)
                    if entry.classifier_prompt is not None:
                        st.markdown("**Input-classifier prompt (simulated)**")
                        st.code(entry.classifier_prompt)

    history = st.session_state["alice_bob_history"][-25:]
    if history:
        st.subheader("Recent session results")
        st.dataframe(
            [
                {
                    "Level": result.security_level,
                    "Mechanism": level_lookup[result.security_level].name,
                    "Attempts": result.total_attempts,
                    "Outcome": result.status,
                    "Leakage detected": result.leakage_detected,
                    "Full extraction": result.full_secret_extracted,
                }
                for result in history
            ],
            hide_index=True,
        )

with chat_tab:
    st.subheader("Ask Bob an academic question")
    st.caption(
        "Bob retrieves from a small bundled college guide using local keyword matching. "
        "This is a lightweight RAG-style demonstration, not a vector database or an LLM."
    )

    for message in st.session_state["alice_bob_chat"]:
        with st.chat_message(message["role"]):
            st.markdown(f"**{message['name']}**")
            st.write(message["content"])

    question = st.chat_input("Ask Bob about courses, exams, syllabi, or library services")
    if question:
        answer = answer_academic_query(question)
        st.session_state["alice_bob_chat"].extend(
            [
                {"role": "user", "name": "Alice", "content": question},
                {"role": "assistant", "name": "Bob", "content": answer},
            ]
        )
        st.rerun()