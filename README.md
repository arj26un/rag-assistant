# Campus AI: FAQ Assistant + RAG Study Assistant

## Setup
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your ANTHROPIC_API_KEY (apps still run offline without it)
```

## Run (from the project root)
```bash
streamlit run faq_assistant/app.py       # Project 1: Smart Campus FAQ Assistant
streamlit run rag_assistant/app.py       # Project 2: Study Assistant using RAG
```

## How it works
**FAQ Assistant:** embeds FAQ entries -> retrieves top 3 for a question -> Claude answers using only those
entries. Low-similarity questions get a polite "contact the help desk" reply and are logged to
`faq_assistant/data/unanswered.log` so admins can add missing FAQs. Edit `data/faqs.json` for your college.

**RAG Study Assistant:** upload PDF/DOCX/TXT/MD -> extract text per page -> overlapping ~180-word chunks ->
MiniLM embeddings in an in-memory cosine index -> top-k retrieval -> Claude answers only from numbered
excerpts and cites them like [1][2]; the UI maps each number to file + page. Includes summary and quiz tools.

## Ideas to extend
Persist the index (FAISS/Chroma), OCR for scanned PDFs (pytesseract), reranker, login/roles, deploy on Streamlit Cloud.
