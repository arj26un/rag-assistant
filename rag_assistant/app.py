"""AI Academic Research & Study Assistant (RAG with citations)
Run (from project root):  streamlit run rag_assistant/app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.llm import get_client  # noqa: E402
from rag_assistant import rag  # noqa: E402


@st.cache_resource(show_spinner="Loading embedding model...")
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


st.set_page_config(page_title="Study Assistant (RAG)", page_icon="📚", layout="wide")
st.title("📚 AI Academic Research & Study Assistant")
st.caption("Upload lecture notes, PDFs and course documents, then ask questions. Answers cite the source pages.")

if "store" not in st.session_state:
    st.session_state.store = rag.VectorStore(get_embedder())
    st.session_state.chat = []
store: rag.VectorStore = st.session_state.store

# ---------------- Sidebar: documents ----------------
with st.sidebar:
    st.header("📄 Study material")
    st.write("LLM mode: **" + ("Claude" if get_client() else "offline (passages only)") + "**")
    files = st.file_uploader("Upload PDF / DOCX / TXT / MD", type=["pdf", "docx", "txt", "md"],
                             accept_multiple_files=True)
    if files and st.button("Process documents", type="primary"):
        for f in files:
            if f.name in store.docs():
                continue
            with st.spinner(f"Indexing {f.name}..."):
                try:
                    pages = rag.extract_pages(f.name, f.getvalue())
                    chunks = rag.chunk_pages(f.name, pages)
                    if not chunks:
                        st.warning(f"No extractable text in {f.name} (scanned PDF?).")
                        continue
                    store.add(chunks)
                    st.success(f"{f.name}: {len(chunks)} chunks")
                except Exception as e:
                    st.error(f"{f.name}: {e}")

    st.divider()
    st.subheader("Indexed documents")
    for d in store.docs():
        c1, c2 = st.columns([4, 1])
        c1.write(d)
        if c2.button("✕", key=f"rm_{d}"):
            store.remove(d)
            st.rerun()
    scope = st.selectbox("Search scope", ["All documents"] + store.docs())
    k = st.slider("Passages to retrieve", 2, 10, 5)
    if st.button("Clear chat"):
        st.session_state.chat = []
        st.rerun()

doc_filter = None if scope == "All documents" else scope

tab_chat, tab_tools = st.tabs(["💬 Ask questions", "🧠 Summary & Quiz"])

# ---------------- Chat tab ----------------
with tab_chat:
    if not store.docs():
        st.info("Upload and process at least one document in the sidebar to begin.")
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                with st.expander("📎 Sources"):
                    for i, (c, s) in enumerate(m["sources"], 1):
                        st.markdown(f"**[{i}] {c.doc}, page {c.page}** _(relevance {s:.2f})_")
                        st.caption(c.text[:500] + ("..." if len(c.text) > 500 else ""))

    q = st.chat_input("Ask something about your material...", disabled=not store.docs())
    if q:
        st.session_state.chat.append({"role": "user", "content": q})
        with st.spinner("Searching your documents..."):
            text, hits = rag.answer_question(store, q, st.session_state.chat[:-1], k=k, doc=doc_filter)
        st.session_state.chat.append({"role": "assistant", "content": text, "sources": hits})
        st.rerun()

# ---------------- Tools tab ----------------
with tab_tools:
    if not store.docs():
        st.info("Upload a document first.")
    else:
        target = st.selectbox("Document", store.docs(), key="tool_doc")
        c1, c2 = st.columns(2)
        if c1.button("Generate study summary"):
            with st.spinner("Summarizing..."):
                st.markdown(rag.summarize(store, target))
        n = c2.number_input("Questions", 3, 10, 5)
        if c2.button("Generate practice quiz"):
            with st.spinner("Writing quiz..."):
                st.markdown(rag.make_quiz(store, target, int(n)))
