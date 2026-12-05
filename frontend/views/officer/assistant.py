"""Loana AI for the officer, scoped to the open customer. The cardholder's is views/cardholder/assistant.py."""
import streamlit as st

import api
from ui import loana
from ui.formatting import markdown_safe

PRESETS = (
    "Why is this customer flagged?",
    "What changed recently?",
    "What would lower the rating?",
)

ASSISTANT_HELP = (
    "Answers questions about this customer's account and the model's reasons. "
    "Lending policy questions are not supported yet."
)


def render(customer_id: str) -> None:
    """Loana AI for the officer, scoped to the open customer.

    History is keyed by customer, so one customer's facts never reach another's
    conversation. Every turn goes through `api.officer_chat`, never the cardholder
    endpoint, which hides the probability on purpose.
    """
    messages = st.session_state.setdefault(f"officer_chat_{customer_id}", [])

    # Messages scroll in their own box; presets and the input stay under it.
    chat = loana.chat_area()
    with chat:
        st.caption(ASSISTANT_HELP)
        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(markdown_safe(message["content"]))
                if message.get("note"):
                    st.caption(message["note"])

    asked = None
    for number, question in enumerate(PRESETS):
        if st.button(
            question, key=f"officer_preset_{customer_id}_{number}", width="stretch"
        ):
            asked = question

    asked = st.chat_input("Ask about this customer", key="officer_ask") or asked or loana.take_pending()
    if not asked:
        return

    sent = [
        *({"role": m["role"], "content": m["content"]} for m in messages),
        {"role": "user", "content": asked},
    ]
    with chat:
        with st.chat_message("user"):
            st.markdown(asked)
        with st.spinner("Reading the account..."):
            try:
                turn = api.officer_chat(customer_id, sent)
            except api.ServiceUnavailable:
                st.info("Assistant not connected yet.")
                return

    messages.append({"role": "user", "content": asked})
    messages.append(
        {"role": "assistant", "content": turn["reply"], "note": turn.get("note", "")}
    )
    st.rerun()
