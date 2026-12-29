"""Local Snowflake documentation assistant. Run from the project root."""
import json
import re
from urllib.parse import quote, urlsplit

import streamlit as st

from src.frontend.client import APIError, RAGClient


st.set_page_config(
    page_title="Snowflake Intelligence Assistant",
    page_icon="❄️",
    layout="wide",
    initial_sidebar_state="expanded",
)

client = RAGClient()
if "rag_history" not in st.session_state:
    st.session_state.rag_history = []


def escape_markdown(value: str) -> str:
    """Display retrieved/generated strings literally, not as active Markdown."""
    value = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return re.sub(r"([\\`*_{}\[\]()#+.!|~\-])", r"\\\1", value).replace("\n", "  \n")


def clear_chat():
    st.session_state.rag_history = []


def safe_source_url(value: str) -> bool:
    try:
        parsed = urlsplit(value)
        return parsed.scheme == "https" and parsed.hostname == "docs.snowflake.com" and parsed.username is None and parsed.password is None
    except ValueError:
        return False


def display_answer(response: dict):
    if response["status"] == "insufficient_context":
        st.info(response["answer"])
    else:
        st.markdown(escape_markdown(response["answer"]))
    m = response["metrics"]
    st.caption(
        f"{m['total_seconds']:.2f}s total · {m['context_chunks']} context chunks · "
        f"{len(response['sources'])} cited sources"
    )
    if response["citation_ids_valid"] is True:
        st.caption("Citation IDs validated. Check the evidence for factual accuracy.")
    elif response["citation_ids_valid"] is False:
        st.warning("Citation IDs could not be validated.")
    if response["sources"]:
        for source in response["sources"]:
            with st.expander(f"[{source['source_id']}] {source['title']}"):
                st.caption(source["section"])
                st.markdown(escape_markdown(source["excerpt"]))
                if safe_source_url(source["url"]):
                    url = quote(source["url"], safe=":/?&=#%+-._~")
                    st.markdown(f"[Open Snowflake documentation]({url})")
                else:
                    st.text(source["url"])
                if source.get("reranker_score") is not None:
                    st.caption(f"Cross-encoder score: {source['reranker_score']:.3f} (ranking signal, not confidence)")
                st.caption(f"Chunk ID: {source['chunk_id']}")
    with st.expander("Response diagnostics"):
        cols = st.columns(3)
        cols[0].metric("Retrieval", f"{m['retrieval_seconds']:.2f}s")
        cols[1].metric("Generation", f"{m['generation_seconds']:.2f}s")
        cols[2].metric("Total", f"{m['total_seconds']:.2f}s")
        cols = st.columns(3)
        cols[0].metric("Retrieved", m["retrieved_chunks"])
        cols[1].metric("Prompt tokens", m["prompt_tokens"])
        cols[2].metric("Output tokens", m["generated_tokens"])
        st.caption(f"LLM calls: {m['llm_call_count']} · Scope guard: {'triggered' if m['scope_guard_triggered'] else 'not triggered'} · Query rewrite: {'yes' if m['rewrite_attempted'] else 'no'}")
        st.caption(f"Request ID: {response['request_id']}")


with st.sidebar:
    st.title("Snowflake AI")
    st.caption("Local documentation assistant")
    st.divider()
    try:
        ready = client.health().status == "ready"
        if ready:
            st.success("API initialized")
        else:
            st.warning("API not ready")
    except APIError:
        ready = False
        st.error("API unavailable")
    st.button("Refresh connection", use_container_width=True)
    st.divider()
    st.subheader("Conversation")
    st.button("Clear conversation", on_click=clear_chat, use_container_width=True)
    if st.session_state.rag_history:
        st.download_button(
            "Export conversation (JSON)",
            data=json.dumps(st.session_state.rag_history, ensure_ascii=False, indent=2),
            file_name="snowflake_conversation.json",
            mime="application/json",
            use_container_width=True,
        )
    st.caption("Questions are answered independently; prior messages are not sent to the model.")
    last = st.session_state.rag_history[-1] if st.session_state.rag_history else None
    if last and last.get("response"):
        st.divider()
        st.subheader("Last request")
        result = last["response"]
        m = result["metrics"]
        st.metric("Response time", f"{m['total_seconds']:.2f} s")
        c1, c2 = st.columns(2)
        c1.metric("Sources", len(result["sources"]))
        c2.metric("LLM calls", m["llm_call_count"])


st.title("Snowflake Intelligence Assistant")
st.caption("Explore warehouse sizing, cost management, query performance and storage using the indexed documentation.")
if not ready:
    st.warning("Start the FastAPI backend in a separate terminal, then refresh the connection.")
    st.code("uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --workers 1", language="powershell")

example = None
if not st.session_state.rag_history:
    st.subheader("Ask a question")
    examples = [
        "How can I reduce warehouse costs?",
        "How do resource monitors work?",
        "How can I investigate slow queries?",
    ]
    cols = st.columns(3)
    for i, question in enumerate(examples):
        if cols[i].button(question, key=f"example_{i}", disabled=not ready, use_container_width=True):
            example = question

for turn in st.session_state.rag_history:
    with st.chat_message("user"):
        st.markdown(escape_markdown(turn["question"]))
    with st.chat_message("assistant"):
        if turn.get("response"):
            display_answer(turn["response"])
        else:
            st.error(turn["error"])

prompt = st.chat_input(
    "Ask about Snowflake documentation",
    max_chars=2000,
    disabled=not ready,
)
question = (prompt or example or "").strip()
if question and ready:
    with st.chat_message("user"):
        st.markdown(escape_markdown(question))
    with st.chat_message("assistant"):
        with st.spinner("Retrieving evidence and generating an answer…"):
            try:
                response = client.ask(question).model_dump(mode="json")
                turn = {"question": question, "response": response}
            except APIError as exc:
                turn = {"question": question, "error": str(exc)}
                if exc.status is not None:
                    turn["http_status"] = exc.status
        st.session_state.rag_history.append(turn)
    st.rerun()
