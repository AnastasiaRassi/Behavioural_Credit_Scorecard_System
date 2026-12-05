"""Loana AI for the cardholder, scoped to their own account. The officer's is views/officer/assistant.py."""
import streamlit as st

import api
from ui import loana
from ui.formatting import markdown_safe

# Fixed questions for the two preset buttons. They go through the same chat endpoint,
# guards and log as anything typed.
PRESETS = {
    "💡 Why flagged?": "Why was my account flagged?",
    "🎯 Next steps": "What can I do this month?",
}

GREETING = (
    "Hi, I'm Loana. Ask me about your account, or pick one of the questions below."
)

DISCLAIMER = "Loana answers from your account's own data and is not financial advice."


def render(token: str, customer_id: str) -> None:
    """Loana AI: questions about this account, answered from the account's own facts.

    The conversation lives in session state and is sent whole each turn; the API
    keeps none. Every reply's wording comes from the API, and only after the customer
    asks, because each reply can cost the API an LLM call.
    """
    key = f"chat_{customer_id}"
    # No API call until the customer asks: the greeting is local, and the real
    # disclaimer replaces the placeholder with the first answer.
    conversation = st.session_state.setdefault(
        key,
        {
            "messages": [{"role": "assistant", "content": GREETING, "local": True}],
            "disclaimer": DISCLAIMER,
        },
    )

    # Messages scroll in their own box; presets and the input stay under it.
    chat = loana.chat_area()
    with chat:
        for message in conversation["messages"]:
            _bubble(message)

    asked = None
    for column, (label, question) in zip(st.columns(len(PRESETS)), PRESETS.items()):
        if column.button(label, key=f"preset_{customer_id}_{label}", width="stretch"):
            asked = question

    asked = st.chat_input("Ask why, or what would help") or asked or loana.take_pending()
    st.caption(conversation["disclaimer"])
    if not asked:
        return

    conversation["messages"].append({"role": "user", "content": asked})
    sent = [
        {"role": m["role"], "content": m["content"]}
        for m in conversation["messages"]
        if not m.get("local")
    ]
    with chat:
        _bubble(conversation["messages"][-1])
        with st.spinner("Thinking about your account..."):
            try:
                turn = api.chat(customer_id, token, sent)
                conversation["disclaimer"] = turn.get("disclaimer") or DISCLAIMER
                # The API's fallback note is for logs and officers; a cardholder is not shown it.
                reply = {"role": "assistant", "content": turn["reply"]}
            except api.ServiceUnavailable:
                reply = {
                    "role": "assistant",
                    "content": "I could not reach the service just now. Please try again.",
                }
    conversation["messages"].append(reply)
    st.rerun()


def _bubble(message: dict) -> None:
    with st.chat_message(message["role"]):
        # Escaped, or a pair of dollar amounts in one reply renders as a formula.
        st.markdown(markdown_safe(message["content"]))
