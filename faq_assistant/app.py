"""Smart Campus FAQ Assistant
Run (from project root):  streamlit run faq_assistant/app.py
"""
import json, sys, datetime
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.llm import ask_llm, get_client  # noqa: E402

DATA = Path(__file__).parent / "data" / "faqs.json"
UNANSWERED = Path(__file__).parent / "data" / "unanswered.log"
THRESHOLD = 0.35  # below this similarity we say "I don't know"
CONTACT = "the Student Help Desk (helpdesk@college.edu, ext. 100)"

SYSTEM = f"""You are the Smart Campus FAQ Assistant for a college.
Answer ONLY using the FAQ entries provided. Be concise, friendly and accurate.
If the entries do not contain the answer, say you don't know and suggest contacting {CONTACT}.
Never invent dates, fees, phone numbers or policies."""


@st.cache_resource(show_spinner="Loading language model...")
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource
def load_index():
    faqs = json.loads(DATA.read_text(encoding="utf-8"))
    emb = get_embedder().encode([f["q"] + " " + f["a"] for f in faqs], normalize_embeddings=True)
    return faqs, np.asarray(emb)


def retrieve(query: str, k: int = 3):
    faqs, emb = load_index()
    qv = get_embedder().encode([query], normalize_embeddings=True)[0]
    scores = emb @ qv
    top = np.argsort(-scores)[:k]
    return [(faqs[i], float(scores[i])) for i in top]


def answer(query: str, history: list):
    hits = retrieve(query)
    best = hits[0][1]
    if best < THRESHOLD:
        with UNANSWERED.open("a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now().isoformat()}\t{query}\n")
        return (f"I'm sorry, I couldn't find that in my FAQ. Please contact {CONTACT}.", hits)

    context = "\n\n".join(f"Q: {f['q']}\nA: {f['a']}" for f, _ in hits)
    msgs = [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    msgs.append({"role": "user", "content": f"FAQ entries:\n{context}\n\nStudent question: {query}"})
    text = ask_llm(SYSTEM, msgs, max_tokens=400)
    if text is None or text.startswith("[LLM error"):  # offline fallback
        text = hits[0][0]["a"]
    return text, hits


st.set_page_config(page_title="Smart Campus FAQ Assistant", page_icon="🎓")
st.title("🎓 Smart Campus FAQ Assistant")
st.caption("Ask about fees, attendance, hostel, library, exams, placements and more.")

with st.sidebar:
    st.header("About")
    st.write("Answers come from the college FAQ knowledge base (`data/faqs.json`).")
    st.write("LLM mode: **" + ("Claude" if get_client() else "offline (top FAQ match)") + "**")
    st.subheader("Try asking")
    for s in ["When is the library open?", "How much attendance do I need?", "How do I get a bonafide certificate?"]:
        if st.button(s):
            st.session_state["pending"] = s
    with st.expander("Admin: unanswered questions"):
        if UNANSWERED.exists():
            st.code(UNANSWERED.read_text(encoding="utf-8")[-2000:] or "none")
        else:
            st.write("None yet.")

if "history" not in st.session_state:
    st.session_state.history = [{"role": "assistant", "content": "Hi! I'm your campus assistant. How can I help?"}]

for m in st.session_state.history:
    st.chat_message(m["role"]).write(m["content"])

query = st.chat_input("Ask a question...") or st.session_state.pop("pending", None)
if query:
    st.chat_message("user").write(query)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Claude requires the first message to be from the user, so skip the greeting
            reply, hits = answer(query, [m for m in st.session_state.history[1:]])
        st.write(reply)
        with st.expander("Related FAQs"):
            for f, s in hits:
                st.markdown(f"**{f['q']}** _(match {s:.2f})_")
    st.session_state.history += [{"role": "user", "content": query}, {"role": "assistant", "content": reply}]
