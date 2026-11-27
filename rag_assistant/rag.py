"""Core RAG logic: extraction, chunking, embedding, retrieval, grounded answering."""
import io
import re
from dataclasses import dataclass

import numpy as np

from common.llm import ask_llm


@dataclass
class Chunk:
    doc: str
    page: int
    text: str


# ---------- 1. Extraction ----------
def extract_pages(name: str, data: bytes) -> list[tuple[int, str]]:
    """Returns [(page_number, text)]. Supports pdf, docx, txt, md."""
    ext = name.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    if ext == "docx":
        from docx import Document
        paras = [p.text for p in Document(io.BytesIO(data)).paragraphs if p.text.strip()]
        # docx has no fixed pages -> group into "sections" of 25 paragraphs
        return [(i // 25 + 1, "\n".join(paras[i:i + 25])) for i in range(0, len(paras), 25)]
    if ext in ("txt", "md"):
        text = data.decode("utf-8", errors="ignore")
        parts = [text[i:i + 3000] for i in range(0, len(text), 3000)]
        return [(i + 1, p) for i, p in enumerate(parts)]
    raise ValueError(f"Unsupported file type: .{ext}")


# ---------- 2. Chunking ----------
def chunk_pages(doc: str, pages, size: int = 180, overlap: int = 40) -> list[Chunk]:
    chunks, step = [], size - overlap
    for page, text in pages:
        words = re.sub(r"\s+", " ", text).strip().split(" ")
        if not words or words == [""]:
            continue
        for i in range(0, len(words), step):
            piece = words[i:i + size]
            if len(piece) < 15 and i > 0:
                continue
            chunks.append(Chunk(doc, page, " ".join(piece)))
    return chunks


# ---------- 3. Vector index ----------
class VectorStore:
    DIM = 384  # all-MiniLM-L6-v2

    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.matrix = np.zeros((0, self.DIM), dtype="float32")

    def docs(self) -> list[str]:
        return sorted({c.doc for c in self.chunks})

    def add(self, chunks: list[Chunk]):
        if not chunks:
            return
        emb = self.embedder.encode([c.text for c in chunks], normalize_embeddings=True,
                                   batch_size=32, show_progress_bar=False)
        self.matrix = np.vstack([self.matrix, np.asarray(emb, dtype="float32")])
        self.chunks += chunks

    def remove(self, doc: str):
        keep = [i for i, c in enumerate(self.chunks) if c.doc != doc]
        self.chunks = [self.chunks[i] for i in keep]
        self.matrix = self.matrix[keep] if keep else np.zeros((0, self.DIM), dtype="float32")

    def search(self, query: str, k: int = 5, doc: str | None = None):
        if not self.chunks:
            return []
        qv = self.embedder.encode([query], normalize_embeddings=True)[0]
        scores = self.matrix @ qv
        out = []
        for i in np.argsort(-scores):
            if doc and self.chunks[i].doc != doc:
                continue
            out.append((self.chunks[i], float(scores[i])))
            if len(out) == k:
                break
        return out

    def spread_sample(self, doc: str, n: int = 14) -> list[Chunk]:
        """Evenly spaced chunks across a document (for summaries / quizzes)."""
        cs = [c for c in self.chunks if c.doc == doc]
        if len(cs) <= n:
            return cs
        idx = np.linspace(0, len(cs) - 1, n).astype(int)
        return [cs[i] for i in idx]


# ---------- 4. Grounded generation ----------
SYSTEM = """You are an AI study assistant. Answer the student's question using ONLY the numbered
source excerpts provided. Rules:
1. Cite every factual statement with its source number in square brackets, e.g. [1] or [2][3].
2. If the sources do not contain the answer, reply exactly: "I couldn't find this in the uploaded material."
3. Do not use outside knowledge. Do not invent citations.
4. Explain clearly for a student; use short paragraphs or bullets when helpful."""

MIN_SCORE = 0.20


def format_sources(hits) -> str:
    return "\n\n".join(f"[{i}] ({c.doc}, p.{c.page})\n{c.text}" for i, (c, _) in enumerate(hits, 1))


def answer_question(store: VectorStore, question: str, history: list, k: int = 5, doc: str | None = None):
    hits = [h for h in store.search(question, k=k, doc=doc) if h[1] >= MIN_SCORE]
    if not hits:
        return "I couldn't find this in the uploaded material.", []
    msgs = [{"role": m["role"], "content": m["content"]} for m in history[-4:]]
    while msgs and msgs[0]["role"] != "user":  # API needs a user-first conversation
        msgs.pop(0)
    msgs.append({"role": "user", "content": f"Sources:\n{format_sources(hits)}\n\nQuestion: {question}"})
    text = ask_llm(SYSTEM, msgs, max_tokens=900)
    if text is None:  # no API key -> extractive fallback
        text = "**(Offline mode: showing the most relevant passages)**\n\n" + "\n\n".join(
            f"[{i}] {c.text[:400]}..." for i, (c, _) in enumerate(hits, 1))
    return text, hits


def summarize(store: VectorStore, doc: str) -> str:
    chunks = store.spread_sample(doc)
    ctx = "\n\n".join(f"(p.{c.page}) {c.text}" for c in chunks)
    out = ask_llm("You summarize study material faithfully. Cite page numbers like (p.3). Use only the text given.",
                  [{"role": "user", "content": f"Write a structured study summary (key concepts, definitions, takeaways) of '{doc}':\n\n{ctx}"}],
                  max_tokens=1200)
    return out or "Summaries need an ANTHROPIC_API_KEY."


def make_quiz(store: VectorStore, doc: str, n: int = 5) -> str:
    chunks = store.spread_sample(doc)
    ctx = "\n\n".join(f"(p.{c.page}) {c.text}" for c in chunks)
    out = ask_llm("You write exam practice questions strictly from the given text.",
                  [{"role": "user", "content": f"Create {n} multiple-choice questions (4 options each) from '{doc}'. After each, give the correct answer and a one-line explanation with page reference.\n\n{ctx}"}],
                  max_tokens=1500)
    return out or "Quizzes need an ANTHROPIC_API_KEY."
