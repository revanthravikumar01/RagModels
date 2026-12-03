"""
Streamlit frontend for the Farmers Assistant Chatbot.

Run with:   streamlit run app.py

This file only handles the user interface. All document processing,
searching and answering happens in backend.py (and nlp.py).
"""

import re

import streamlit as st

import backend
import nlp


st.set_page_config(page_title="Farmers Assistant Chatbot", page_icon="🌾", layout="wide")

st.markdown(
    """
    <style>
    .block-container { max-width: 940px; padding-top: 2.5rem; }
    mark { background: #fff1a8; padding: 0 3px; border-radius: 3px; }
    .source-text { font-size: 0.9rem; line-height: 1.6; }
    </style>
    """,
    unsafe_allow_html=True,
)

EXAMPLE_QUESTIONS = [
    "How can brown planthopper be managed in rice?",
    "What is the seed rate for a rice nursery?",
    "Which fungicides control blast disease?",
]


# ---------------------------------------------------------------------------
# Load the backend once. st.cache_resource keeps the same object between
# Streamlit reruns, so the models and index are not reloaded every time the
# user clicks something.
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the language models and document index (the first start can take a few minutes)...")
def get_knowledge_base() -> backend.KnowledgeBase:
    return backend.KnowledgeBase()


@st.cache_data(ttl=30, show_spinner=False)
def get_llm_status() -> tuple[bool, str]:
    return backend.check_llm()


def escape_markdown(text: str) -> str:
    """Stop filenames or PDF text from being interpreted as Markdown/LaTeX."""
    return re.sub(r"([\\`*_{}\[\]<>#|$~])", r"\\\1", text)


def ask_example(question: str) -> None:
    st.session_state.pending_question = question


# ---------------------------------------------------------------------------
# Showing answers
# ---------------------------------------------------------------------------

def render_sources(sources: list[dict], keywords: list[str]) -> None:
    if not sources:
        return
    labels = list(dict.fromkeys(source["label"] for source in sources))
    st.markdown(" ".join(f":green-badge[📄 {escape_markdown(label)}]" for label in labels))
    with st.expander(f"Show the source text ({len(sources)})"):
        for source in sources:
            st.markdown(f"**[{source['number']}] {escape_markdown(source['label'])}**")
            # Safe: highlight_html escapes the PDF text before adding <mark> tags.
            st.markdown(
                f"<div class='source-text'>{nlp.highlight_html(source['text'][:1500], keywords)}</div>",
                unsafe_allow_html=True)
            st.divider()


def render_verbatim(message: dict) -> None:
    """A table row shown exactly as it is written in the document."""
    query_info = message.get("query_info", {})
    source = message["sources"][0]
    st.markdown("Here is what the document says. It is **copied exactly**, not rewritten by the AI:")
    with st.container(border=True):
        st.markdown(f"**{escape_markdown(source['row_label'])}**")
        # Safe: highlight_html escapes the PDF text before adding <mark> tags.
        st.markdown(
            f"<div class='source-text'>{nlp.highlight_html(source['text'], query_info.get('keywords', []))}</div>",
            unsafe_allow_html=True)
    if query_info.get("notes"):
        st.caption("ℹ️ " + escape_markdown(" · ".join(query_info["notes"])))
    st.markdown(f":green-badge[📄 {escape_markdown(source['label'])}]")
    st.caption("Doses and amounts are the document's own. Open the PDF page to see the whole table.")


def render_assistant(message: dict) -> None:
    status = message["status"]
    answer = message["answer"]
    query_info = message.get("query_info", {})

    if status == "answered" and message.get("mode") == "verbatim":
        render_verbatim(message)
        return

    if status == "llm_error":
        st.error(answer)
    elif status in ("insufficient", "no_documents"):
        st.warning(answer)
        if status == "insufficient":
            st.caption("Answers come only from the documents in the knowledge base. "
                       "Try rephrasing the question, or add a PDF that covers this topic.")
    else:
        # Two spaces before a newline make Markdown keep the model's line breaks.
        st.markdown(answer.replace("$", r"\$").replace("\n", "  \n"))
        if query_info.get("notes"):
            st.caption("ℹ️ " + escape_markdown(" · ".join(query_info["notes"])))

    render_sources(message.get("sources", []), query_info.get("keywords", []))

    if status == "answered":
        model = f" Written by {message['model']}." if message.get("model") else ""
        st.caption("AI-generated from the sources above. Please check the source text "
                   "before acting on it." + model)


kb = get_knowledge_base()

for key, default in [("messages", []), ("upload_results", []),
                     ("notice", None), ("pending_question", None)]:
    if key not in st.session_state:
        st.session_state[key] = default

documents = kb.list_documents()
llm_ok, llm_message = get_llm_status()


# ---------------------------------------------------------------------------
# Sidebar: knowledge base
# ---------------------------------------------------------------------------

with st.sidebar:
    st.subheader("📚 Knowledge base")
    passage_total = sum(doc["chunk_count"] for doc in documents)
    st.caption(f"{len(documents)} document(s) · {passage_total:,} searchable passages")

    with st.expander("➕ Add PDF documents", expanded=not documents):
        with st.form("upload_form", clear_on_submit=True, border=False):
            uploaded_files = st.file_uploader(
                f"PDF files, up to {backend.MAX_UPLOAD_MB} MB each",
                type=["pdf"],
                accept_multiple_files=True,
            )
            submitted = st.form_submit_button("Add to knowledge base", type="primary")

        if submitted:
            if not uploaded_files:
                st.session_state.upload_results = [
                    {"status": "error", "message": "Please choose at least one PDF file first."}]
            else:
                results = []
                for uploaded in uploaded_files:
                    with st.status(f"Processing {uploaded.name}...", expanded=False) as status:
                        status.write("Checking the file, reading tables and text, creating the search index...")
                        result = kb.add_pdf(uploaded.getvalue(), uploaded.name)
                        state = "complete" if result["status"] in ("added", "duplicate") else "error"
                        status.update(label=uploaded.name, state=state)
                    results.append(result)
                st.session_state.upload_results = results
                st.rerun()

    for result in st.session_state.upload_results:
        if result["status"] == "added":
            st.success(result["message"])
        elif result["status"] == "duplicate":
            st.info(result["message"])
        else:
            st.error(result["message"])

    if st.session_state.notice:
        st.success(st.session_state.notice)
        st.session_state.notice = None

    if not documents:
        st.info("No documents yet. Add a PDF to start asking questions.")

    for doc in documents:
        is_original = doc["source_type"] == "original"
        with st.container(border=True):
            if is_original:
                st.markdown("**Original rice collection**  \n:blue-badge[From data/chunks.txt]")
                st.caption(f"{doc['chunk_count']:,} passages · page numbers not available")
            else:
                st.markdown(f"**{escape_markdown(doc['display_name'])}**  \n:green-badge[Uploaded]")
                st.caption(f"{doc['pages']} pages · {doc['chunk_count']:,} passages")

            with st.popover("Remove"):
                st.write("Remove this document from the knowledge base?")
                if is_original:
                    st.caption("Your file data/chunks.txt is not deleted. You can add it back later.")
                if st.button("Yes, remove it", key=f"remove_{doc['doc_id']}", type="primary"):
                    st.session_state.notice = kb.remove_document(doc["doc_id"])
                    st.session_state.upload_results = []
                    st.rerun()

    has_original = any(doc["source_type"] == "original" for doc in documents)
    if backend.ORIGINAL_CHUNKS_FILE.exists():
        label = "Re-import data/chunks.txt" if has_original else "Restore the original rice collection"
        if st.button(label, help="Rebuilds the original collection from data/chunks.txt."):
            with st.spinner("Importing data/chunks.txt..."):
                st.session_state.notice = kb.import_original_chunks()
            st.rerun()

    st.divider()
    with st.expander("⚙️ Settings"):
        min_relevance = st.slider(
            "Strictness", 0.0, 0.5, backend.DEFAULT_MIN_RELEVANCE, 0.01,
            help="Higher means the assistant refuses more often instead of risking a weak match. "
                 "A high score shows a passage looks relevant, not that the answer is guaranteed correct.")
        top_k = st.slider("Passages used for each answer", 1, 8, backend.DEFAULT_TOP_K)
        verbatim_rows = st.checkbox(
            "Show treatment tables exactly as written", value=True,
            help="When the best match is a pest or disease row of a table (with its doses), show the row "
                 "word for word instead of letting the AI rewrite it. Recommended: the AI can drop or change doses.")

    if st.button("🗑️ Clear conversation"):
        st.session_state.messages = []
        st.rerun()


# ---------------------------------------------------------------------------
# Main area: header, chat
# ---------------------------------------------------------------------------

st.title("🌾 Farmers Assistant Chatbot")
st.markdown("Ask a question in plain English. Answers come **only from the documents in the "
            "knowledge base**, together with the page they were found on.")
st.markdown(" ".join([
    ":green-badge[● AI model ready]" if llm_ok else ":red-badge[● AI model not available]",
    f":gray-badge[{len(documents)} document(s)]",
]))
if not llm_ok:
    st.error(llm_message)

typed_question = st.chat_input(
    "Ask a question about your documents..." if documents else "Add a document to start chatting",
    max_chars=500,
    disabled=not documents,
)
question = st.session_state.pending_question or typed_question
st.session_state.pending_question = None

if not st.session_state.messages and not question:
    if documents:
        st.markdown("##### Try asking")
        for example in EXAMPLE_QUESTIONS:
            st.button(example, key=f"example_{example}", on_click=ask_example, args=(example,))
    else:
        st.info("👋 Welcome! Open **Add PDF documents** in the sidebar, add a farming guide, "
                "and then ask your questions here.")
    st.caption("Always confirm pesticide and fertiliser decisions with your local agricultural officer.")

for message in st.session_state.messages:
    avatar = "🧑‍🌾" if message["role"] == "user" else "🌾"
    with st.chat_message(message["role"], avatar=avatar):
        if message["role"] == "user":
            st.text(message["content"])
        else:
            render_assistant(message)

if question:
    previous = next((m["content"] for m in reversed(st.session_state.messages)
                     if m["role"] == "user"), None)
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍🌾"):
        st.text(question)

    with st.chat_message("assistant", avatar="🌾"):
        with st.status("Searching your documents...", expanded=False) as status:
            result = kb.answer(question, min_relevance=min_relevance, top_k=top_k,
                               previous_question=previous, verbatim_rows=verbatim_rows,
                               on_progress=lambda text: status.update(label=text))
            if result.status == "answered" and result.mode == "verbatim":
                status.update(label="Found the matching table row", state="complete")
            elif result.status == "answered":
                status.update(label=f"Answer ready · based on {len(result.sources)} passage(s)",
                              state="complete")
            elif result.status == "llm_error":
                status.update(label="The AI model could not answer", state="error")
            else:
                status.update(label="No matching information found", state="complete")
        message = {
            "role": "assistant",
            "answer": result.answer,
            "status": result.status,
            "sources": result.sources,
            "query_info": result.query_info,
            "model": result.model,
            "mode": result.mode,
        }
        render_assistant(message)
    st.session_state.messages.append(message)
