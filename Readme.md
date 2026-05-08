# PolicyIQ — Vectorless RAG for Company Policy Documents

> Ask questions about your company policies in plain English.
> Powered by **BM25 + Cross-Encoder Reranker + Groq (Llama 3.3 70B)**. No vectors. No GPU. No embedding API.

---

## What Is This?

PolicyIQ is a **Retrieval-Augmented Generation (RAG)** application that lets you upload policy documents (PDF or TXT) and ask questions about them in natural language. Instead of using vector embeddings, it uses **BM25** (a classic lexical search algorithm) combined with a **neural cross-encoder reranker** to find the most relevant passages, then sends them to **Groq's Llama 3.3 70B** for a grounded, detailed answer.

Upload your documents and start asking questions immediately in plain English.

---

## How the RAG Pipeline Works

```
User Question
      │
      ▼
 ┌─────────────────────────────┐
 │  Stage 1: BM25 Retrieval    │  ← Fast lexical search
 │  Scores all chunks by       │    keyword frequency + IDF
 │  keyword match              │    Returns top-20 candidates
 └─────────────┬───────────────┘
               │ top-20 chunks
               ▼
 ┌─────────────────────────────┐
 │  Stage 2: Cross-Encoder     │  ← Neural reranker
 │  Reranker                   │    Jointly encodes (query, chunk)
 │  Re-scores each pair        │    Returns top-5 most relevant
 └─────────────┬───────────────┘
               │ top-5 chunks
               ▼
 ┌─────────────────────────────┐
 │  Stage 3: Groq LLM          │  ← llama-3.3-70b-versatile
 │  Answers strictly from      │    Grounded, no hallucination
 │  retrieved context only     │    Elaborated, well-structured
 └─────────────┬───────────────┘
               │
               ▼
         Final Answer
     + Source Citations
```

**Why two stages?** BM25 is extremely fast and handles exact keyword matches perfectly, but it cannot understand meaning. The cross-encoder adds semantic understanding without requiring you to embed your entire document corpus — it only runs on the 20 candidates BM25 already narrowed down, so it stays fast.

---

## Project Structure

```
Vectorless Rag Policies/
│
├── backend/
│   ├── main.py          ← FastAPI: BM25, reranker, Groq
│   ├── .env             ← GROQ_API_KEY goes here
│   └── uploads/         ← Uploaded files stored here (auto-created)
│
├── frontend/
│   ├── app.py           ← Flask: UI server + proxy to FastAPI
│   └── templates/
│       └── index.html   ← Full chat UI
│
└── venv/                ← Python virtual environment
```

---

## Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **Frontend** | Flask + HTML/CSS/JS | UI and request proxying |
| **Backend** | FastAPI + Uvicorn | API server and RAG logic |
| **Retrieval** | BM25 (rank-bm25) | Fast lexical search |
| **Reranking** | Cross-Encoder (sentence-transformers) | Semantic relevance scoring |
| **PDF Parsing** | pdfplumber | Text extraction from PDFs |
| **LLM** | Groq — llama-3.3-70b-versatile | Answer generation |
| **Config** | python-dotenv | Environment variable loading |

---

## Prerequisites

- Python 3.10 or higher
- A free Groq API key → [console.groq.com](https://console.groq.com)
- Internet connection on first run (to download the reranker model, ~90MB, one time only)

---

## Installation

### 1. Clone or download the project

```bash
cd "C:\Users\YourName\Downloads"
# extract the project folder
cd "Vectorless Rag Policies"
```

### 2. Create and activate a virtual environment

```bash
# Create venv
python -m venv venv

# Activate on Windows (PowerShell)
venv\Scripts\activate

# Activate on Mac/Linux
source venv/bin/activate
```

### 3. Install all dependencies

```bash
pip install fastapi uvicorn flask rank-bm25 sentence-transformers pdfplumber groq requests pydantic python-dotenv python-multipart
```

### 4. Set your Groq API key

Create a file called `.env` inside the `backend/` folder:

```
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

Get your free API key at [console.groq.com](https://console.groq.com). There are no spaces around the `=` sign.

---

## Running the Application

You need **two terminals** open at the same time, both with the venv activated.

**Terminal 1 — FastAPI Backend:**
```bash
cd "Vectorless Rag Policies\backend"
python -m uvicorn main:app --reload --port 8000
```

**Terminal 2 — Flask Frontend:**
```bash
cd "Vectorless Rag Policies\frontend"
python app.py
```

Then open your browser and go to: **http://localhost:5000**

> **Note:** On first startup, the reranker model (`ms-marco-MiniLM-L-6-v2`, ~90MB) will be downloaded from HuggingFace automatically. This happens once and is cached locally after that.

---

## Using the Application

### Uploading Documents
1. Click the upload area on the left sidebar or drag and drop files onto it
2. Supports **PDF** and **TXT** files
3. Click **Upload Selected Files**
4. The document is chunked and indexed immediately
5. You can upload multiple documents — they are all searched together

### Asking Questions
1. Type your question in the chat input at the bottom
2. Press **Enter** or click the send button
3. The answer appears with source citation tags below it
4. Click any source tag to expand it and read the exact chunk that was retrieved

### Understanding Source Tags
Each answer shows source tags with a relevance label:

| Label | Meaning |
|---|---|
| 🟢 **High** | Cross-encoder is very confident this chunk answers the question |
| 🟡 **Good** | Strong match, likely contains the answer |
| 🟠 **Fair** | Partial match, may contain related information |
| 🔴 **Low** | Weak match, included as supporting context only |

---

## Configuration

### Changing the LLM Model

In `backend/main.py`, find the `GROQ_MODEL` constant near the top and change it:

```python
# Options:
GROQ_MODEL = "llama-3.3-70b-versatile"   # Best quality (default)
GROQ_MODEL = "llama-3.1-8b-instant"      # Fastest, lowest latency
GROQ_MODEL = "mixtral-8x7b-32768"        # 32k context window
GROQ_MODEL = "gemma2-9b-it"              # Google Gemma 2
```

### Changing Chunk Size

In `backend/main.py`, find the `chunk_text` function:

```python
def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80):
```

- **`chunk_size`** — number of words per chunk (default: 400 ≈ 520 tokens)
- **`overlap`** — words shared between consecutive chunks (default: 80, ~20%)

Increase `chunk_size` if your answers feel incomplete. Decrease it if retrieved chunks contain too much irrelevant content.

### Changing BM25 Retrieval Count

In `backend/main.py`, the `QueryRequest` model controls defaults:

```python
class QueryRequest(BaseModel):
    query:        str
    bm25_top_k:   int = 20   # candidates sent to reranker
    rerank_top_k: int = 5    # final chunks sent to LLM
```

Increase `bm25_top_k` if relevant chunks are being missed. Increase `rerank_top_k` to send more context to the LLM (uses more tokens per query).

---

## Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `uvicorn` not recognized | Windows PATH issue | Use `python -m uvicorn` instead of `uvicorn` |
| `No module named 'flask'` | Packages installed outside venv | Activate venv first, then `pip install flask` |
| `GROQ_API_KEY` error | `.env` not being read | Install `python-dotenv`, add `load_dotenv()` at top of `main.py` |
| `TemplateNotFound: index.html` | Wrong folder structure | Move `index.html` into `frontend/templates/` subfolder |
| `python-multipart` error | Missing dependency | Run `pip install python-multipart` |
| Reranker model slow on first query | Downloading ~90MB model | Wait once — it caches locally after the first download |
| Answer says "I don't have information" | Query words don't match document words | Try rephrasing using words closer to how the document is written |

---

## Why Vectorless?

Traditional RAG uses embedding models to convert text into high-dimensional vectors, then finds similar vectors using approximate nearest-neighbour search. This works well but requires:

- An embedding model (local GPU or paid API calls per document and per query)
- A vector database (Pinecone, Weaviate, ChromaDB, etc.)
- Re-embedding all documents when the embedding model changes

This project uses BM25 instead — a proven algorithm from 1994 that scores documents purely by keyword statistics. Combined with a neural cross-encoder reranker (which runs locally on CPU in milliseconds), the retrieval quality is competitive with full vector RAG for structured documents like policy manuals, legal text, and technical documentation where exact terminology matters.

**BM25 is the right choice when:**
- Documents use precise, domain-specific terminology
- Exact keyword matching matters (policy numbers, section codes, dates)
- You want fast setup with no external services
- You are running on CPU-only hardware

**Vector RAG is better when:**
- Users describe things very differently from how documents are written
- Your corpus is multilingual
- You have 100,000+ documents
- Semantic similarity across loosely-related concepts is important

---

## License

This project is for educational and internal use. The reranker model (`ms-marco-MiniLM-L-6-v2`) is from HuggingFace and is licensed under Apache 2.0.