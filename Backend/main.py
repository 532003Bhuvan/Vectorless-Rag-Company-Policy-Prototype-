"""
============================================================
 COMPANY POLICY RAG — FastAPI Backend
 Vectorless RAG: BM25 + Cross-Encoder Reranker + Groq LLM
 Persistence: SQLite (built into Python — zero extra install)
============================================================

WHAT PERSISTS ACROSS RESTARTS / RELOADS:
  ✅ Uploaded documents and their chunks  (table: documents + chunks)
  ✅ Chat sessions and full message history (table: sessions + messages)

WHAT HAPPENS ON STARTUP:
  1. SQLite tables created if they don't exist
  2. All previously uploaded documents loaded into memory
  3. BM25 index rebuilt from those documents automatically
  → Server is immediately queryable with all previous data intact

SQLITE FILE: backend/rag_store.db  (auto-created on first run)
"""

import os
import re
import time
import sqlite3
import uuid
from pathlib import Path
from contextlib import contextmanager

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import pdfplumber
from groq import Groq


# ═══════════════════════════════════════════════════════════════════
#  APP SETUP
# ═══════════════════════════════════════════════════════════════════

app = FastAPI(title="Company Policy RAG API — Persistent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Paths ──────────────────────────────────────────────────────────
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

DB_PATH = Path("rag_store.db")  # single SQLite file for everything

# ── In-memory RAG state (rebuilt from DB on startup) ───────────────
DOCUMENT_STORE = {}   # {doc_id: {name, chunks, char_count, uploaded_at}}
BM25_INDEX     = None
ALL_CHUNKS     = []
CHUNK_METADATA = []

# ── Models ─────────────────────────────────────────────────────────
print("Loading reranker model...")
RERANKER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
print("Reranker ready.")

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Change this string to switch models instantly:
#   "llama-3.3-70b-versatile"  → best quality (recommended)
#   "llama-3.1-8b-instant"     → fastest
#   "mixtral-8x7b-32768"       → 32k context window
GROQ_MODEL = "llama-3.3-70b-versatile"


# ═══════════════════════════════════════════════════════════════════
#  SECTION 1: SQLITE — DATABASE SETUP
#
#  Four tables:
#    documents — one row per uploaded file
#    chunks    — one row per text chunk (many per document)
#    sessions  — one row per chat session (browser tab / user)
#    messages  — one row per message (user or assistant)
# ═══════════════════════════════════════════════════════════════════

@contextmanager
def get_db():
    """
    Context manager that opens a SQLite connection, yields it,
    commits on success, rolls back on error, always closes.

    Usage:
        with get_db() as conn:
            conn.execute("SELECT ...")
    """
    conn = sqlite3.connect(DB_PATH)
    # row_factory makes rows accessible as dicts: row["col_name"]
    conn.row_factory = sqlite3.Row
    # Enable foreign keys so ON DELETE CASCADE works
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db():
    """
    Create all tables on first run. Safe to call on every startup —
    CREATE TABLE IF NOT EXISTS is idempotent.
    """
    with get_db() as conn:
        conn.executescript("""
            -- ── Documents ──────────────────────────────────────────
            CREATE TABLE IF NOT EXISTS documents (
                doc_id      TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                char_count  INTEGER NOT NULL,
                uploaded_at REAL NOT NULL
            );

            -- ── Chunks ─────────────────────────────────────────────
            -- Each chunk belongs to one document.
            -- Deleting a document cascades and removes all its chunks.
            CREATE TABLE IF NOT EXISTS chunks (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id      TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text        TEXT NOT NULL,
                FOREIGN KEY (doc_id)
                    REFERENCES documents(doc_id)
                    ON DELETE CASCADE
            );

            -- ── Sessions ───────────────────────────────────────────
            -- A session represents one conversation thread.
            -- The frontend creates a session_id (UUID) and sends it
            -- with every query. This allows multiple users / tabs
            -- to have independent chat histories.
            CREATE TABLE IF NOT EXISTS sessions (
                session_id  TEXT PRIMARY KEY,
                created_at  REAL NOT NULL,
                title       TEXT            -- optional: first user message
            );

            -- ── Messages ───────────────────────────────────────────
            -- Every user question and assistant answer is stored here.
            -- role is "user" or "assistant".
            -- sources_json stores the retrieved chunks as JSON text
            -- so the frontend can re-render citations on reload.
            CREATE TABLE IF NOT EXISTS messages (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT NOT NULL,
                role        TEXT NOT NULL,
                content     TEXT NOT NULL,
                sources_json TEXT,          -- JSON string, only for assistant messages
                created_at  REAL NOT NULL,
                FOREIGN KEY (session_id)
                    REFERENCES sessions(session_id)
                    ON DELETE CASCADE
            );
        """)
    print(f"Database ready → {DB_PATH.resolve()}")


# ── Document persistence helpers ───────────────────────────────────

def save_document_to_db(doc_id, name, char_count, uploaded_at, chunks):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO documents (doc_id, name, char_count, uploaded_at) VALUES (?,?,?,?)",
            (doc_id, name, char_count, uploaded_at)
        )
        conn.executemany(
            "INSERT INTO chunks (doc_id, chunk_index, text) VALUES (?,?,?)",
            [(doc_id, i, chunk) for i, chunk in enumerate(chunks)]
        )
    print(f"Saved to DB: {name} ({len(chunks)} chunks)")


def delete_document_from_db(doc_id):
    with get_db() as conn:
        conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))


def load_all_documents_from_db():
    store = {}
    with get_db() as conn:
        for doc in conn.execute("SELECT * FROM documents").fetchall():
            doc_id = doc["doc_id"]
            rows   = conn.execute(
                "SELECT text FROM chunks WHERE doc_id = ? ORDER BY chunk_index",
                (doc_id,)
            ).fetchall()
            store[doc_id] = {
                "name":        doc["name"],
                "chunks":      [r["text"] for r in rows],
                "char_count":  doc["char_count"],
                "uploaded_at": doc["uploaded_at"],
            }
    return store


# ── Session / message persistence helpers ──────────────────────────

def get_or_create_session(session_id: str) -> str:
    """
    Return existing session or create a new one.
    If session_id is empty/None, generate a fresh UUID.
    """
    if not session_id:
        session_id = str(uuid.uuid4())

    with get_db() as conn:
        existing = conn.execute(
            "SELECT session_id FROM sessions WHERE session_id = ?",
            (session_id,)
        ).fetchone()

        if not existing:
            conn.execute(
                "INSERT INTO sessions (session_id, created_at) VALUES (?, ?)",
                (session_id, time.time())
            )
    return session_id


def save_message(session_id: str, role: str, content: str, sources_json: str = None):
    """Save a single message (user or assistant) to the database."""
    with get_db() as conn:
        conn.execute(
            """INSERT INTO messages
               (session_id, role, content, sources_json, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (session_id, role, content, sources_json, time.time())
        )


def load_session_messages(session_id: str) -> list:
    """Load all messages for a session, oldest first."""
    with get_db() as conn:
        rows = conn.execute(
            """SELECT role, content, sources_json, created_at
               FROM messages
               WHERE session_id = ?
               ORDER BY created_at ASC""",
            (session_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def load_all_sessions() -> list:
    """Load all sessions with their message count (for session list UI)."""
    with get_db() as conn:
        rows = conn.execute(
            """SELECT s.session_id, s.created_at, s.title,
                      COUNT(m.id) as message_count
               FROM sessions s
               LEFT JOIN messages m ON s.session_id = m.session_id
               GROUP BY s.session_id
               ORDER BY s.created_at DESC""",
        ).fetchall()
    return [dict(r) for r in rows]


def update_session_title(session_id: str, title: str):
    """Set the session title to the first user message (truncated)."""
    with get_db() as conn:
        conn.execute(
            "UPDATE sessions SET title = ? WHERE session_id = ?",
            (title[:80], session_id)   # cap at 80 chars
        )


def delete_session_from_db(session_id: str):
    """Delete session and all its messages (CASCADE handles messages)."""
    with get_db() as conn:
        conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))


# ═══════════════════════════════════════════════════════════════════
#  SECTION 2: DOCUMENT CHUNKING
# ═══════════════════════════════════════════════════════════════════

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """
    Split text into overlapping 400-word windows.
    80-word overlap ensures answers at chunk boundaries are captured.
    ~400 words ≈ 520 tokens — fits well within LLM context windows.
    """
    words  = text.split()
    chunks = []
    start  = 0
    while start < len(words):
        chunk = " ".join(words[start : start + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def extract_text_from_file(file_path: Path, filename: str) -> str:
    if filename.lower().endswith(".pdf"):
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                pt = page.extract_text()
                if pt:
                    text += pt + "\n"
        return text
    elif filename.lower().endswith(".txt"):
        return file_path.read_text(encoding="utf-8", errors="ignore")
    else:
        raise ValueError(f"Unsupported file type: {filename}")


# ═══════════════════════════════════════════════════════════════════
#  SECTION 3: BM25 INDEX
# ═══════════════════════════════════════════════════════════════════

def tokenize(text: str) -> list[str]:
    return re.findall(r'\w+', text.lower())


def rebuild_bm25_index():
    """
    Flatten DOCUMENT_STORE → parallel lists → build BM25 index.
    Called on startup, after every upload, after every delete.
    """
    global BM25_INDEX, ALL_CHUNKS, CHUNK_METADATA

    ALL_CHUNKS     = []
    CHUNK_METADATA = []

    for doc_id, doc_data in DOCUMENT_STORE.items():
        for i, chunk in enumerate(doc_data["chunks"]):
            ALL_CHUNKS.append(chunk)
            CHUNK_METADATA.append({
                "doc_id":       doc_id,
                "doc_name":     doc_data["name"],
                "chunk_index":  i,
                "total_chunks": len(doc_data["chunks"]),
            })

    if ALL_CHUNKS:
        BM25_INDEX = BM25Okapi([tokenize(c) for c in ALL_CHUNKS])
        print(f"BM25 rebuilt: {len(ALL_CHUNKS)} chunks / {len(DOCUMENT_STORE)} docs")
    else:
        BM25_INDEX = None
        print("BM25 cleared — no documents.")


# ═══════════════════════════════════════════════════════════════════
#  SECTION 4: RETRIEVAL PIPELINE
# ═══════════════════════════════════════════════════════════════════

def retrieve_and_rerank(query: str, bm25_top_k: int = 20, rerank_top_k: int = 5):
    """
    Stage 1 — BM25:          Fast lexical search → top-20 candidates.
    Stage 2 — Cross-Encoder: Semantic reranking  → top-5 results.
    """
    if BM25_INDEX is None or not ALL_CHUNKS:
        return []

    bm25_scores = BM25_INDEX.get_scores(tokenize(query))
    top_indices = sorted(range(len(bm25_scores)),
                         key=lambda i: bm25_scores[i], reverse=True)[:bm25_top_k]
    top_indices = [i for i in top_indices if bm25_scores[i] > 0]

    if not top_indices:
        return []

    pairs         = [(query, ALL_CHUNKS[i]) for i in top_indices]
    rerank_scores = RERANKER.predict(pairs)
    ranked        = sorted(zip(top_indices, rerank_scores),
                           key=lambda x: x[1], reverse=True)

    return [
        {
            "text":        ALL_CHUNKS[idx],
            "score":       float(score),
            "bm25_score":  float(bm25_scores[idx]),
            "source":      CHUNK_METADATA[idx]["doc_name"],
            "doc_id":      CHUNK_METADATA[idx]["doc_id"],
            "chunk_index": CHUNK_METADATA[idx]["chunk_index"],
        }
        for idx, score in ranked[:rerank_top_k]
    ]


# ═══════════════════════════════════════════════════════════════════
#  SECTION 5: LLM ANSWER GENERATION (Groq)
# ═══════════════════════════════════════════════════════════════════

def generate_answer(query: str, context_chunks: list) -> str:
    if not context_chunks:
        return "I couldn't find relevant information in the uploaded documents to answer your question."

    context_text = "\n\n---\n\n".join(
        f"[Source: {c['source']}]\n{c['text']}" for c in context_chunks
    )

    system_prompt = (
        "You are a knowledgeable company policy assistant. "
        "Answer the user's question using ONLY the provided document excerpts. "
        "If the answer is not found in the excerpts, say: "
        "'I don't have information about this in the uploaded documents.' "
        "Give thorough, well-structured answers. Explain all relevant rules and conditions. "
        "Use numbered points or short paragraphs to organize your answer. "
        "Always cite the source document and section name when relevant. "
        "Highlight exceptions, edge cases, or important warnings explicitly."
    )

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        max_tokens=2000,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": f"DOCUMENT EXCERPTS:\n{context_text}\n\nQUESTION: {query}\n\nANSWER:"},
        ]
    )
    return response.choices[0].message.content


# ═══════════════════════════════════════════════════════════════════
#  STARTUP EVENT
#  Runs once when FastAPI launches.
#  Restores all documents + rebuilds BM25 — server is ready instantly.
# ═══════════════════════════════════════════════════════════════════

@app.on_event("startup")
def on_startup():
    global DOCUMENT_STORE

    print("── Startup ─────────────────────────────────")
    init_db()

    DOCUMENT_STORE = load_all_documents_from_db()

    if DOCUMENT_STORE:
        total = sum(len(d["chunks"]) for d in DOCUMENT_STORE.values())
        print(f"Restored {len(DOCUMENT_STORE)} doc(s), {total} chunks from DB.")
        rebuild_bm25_index()
    else:
        print("No previous documents found. Fresh start.")

    print("────────────────────────────────────────────")


# ═══════════════════════════════════════════════════════════════════
#  API ENDPOINTS — DOCUMENTS
# ═══════════════════════════════════════════════════════════════════

@app.get("/")
def root():
    return {
        "status":         "ok",
        "docs_loaded":    len(DOCUMENT_STORE),
        "chunks_indexed": len(ALL_CHUNKS),
        "llm":            GROQ_MODEL,
        "db":             str(DB_PATH.resolve()),
    }


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload → extract text → chunk → save to SQLite → rebuild BM25.
    Document survives all future server restarts.
    """
    if not (file.filename.endswith(".pdf") or file.filename.endswith(".txt")):
        raise HTTPException(400, "Only PDF and TXT files are supported.")

    file_path = UPLOAD_DIR / file.filename
    file_path.write_bytes(await file.read())

    try:
        text = extract_text_from_file(file_path, file.filename)
    except Exception as e:
        raise HTTPException(500, f"Text extraction failed: {e}")

    if not text.strip():
        raise HTTPException(400, "Document is empty or unreadable.")

    chunks      = chunk_text(text)
    doc_id      = f"doc_{int(time.time())}_{file.filename}"
    uploaded_at = time.time()

    # Persist to SQLite
    save_document_to_db(doc_id, file.filename, len(text), uploaded_at, chunks)

    # Update in-memory store
    DOCUMENT_STORE[doc_id] = {
        "name":        file.filename,
        "chunks":      chunks,
        "char_count":  len(text),
        "uploaded_at": uploaded_at,
    }

    rebuild_bm25_index()

    return {
        "doc_id":         doc_id,
        "filename":       file.filename,
        "chunks_created": len(chunks),
        "char_count":     len(text),
        "message":        "Document indexed and persisted successfully.",
    }


@app.get("/documents")
def list_documents():
    return {
        "documents": [
            {
                "doc_id":     doc_id,
                "name":       data["name"],
                "chunks":     len(data["chunks"]),
                "char_count": data["char_count"],
            }
            for doc_id, data in DOCUMENT_STORE.items()
        ],
        "total_chunks": len(ALL_CHUNKS),
    }


@app.delete("/documents/{doc_id}")
def delete_document(doc_id: str):
    if doc_id not in DOCUMENT_STORE:
        raise HTTPException(404, "Document not found.")

    name = DOCUMENT_STORE[doc_id]["name"]
    delete_document_from_db(doc_id)
    del DOCUMENT_STORE[doc_id]
    rebuild_bm25_index()

    return {"message": f"'{name}' deleted from index and database."}


# ═══════════════════════════════════════════════════════════════════
#  API ENDPOINTS — SESSIONS & CHAT
#
#  How sessions work:
#    1. Frontend generates a UUID session_id on first load and
#       stores it in localStorage.
#    2. Every query sends that session_id along with the question.
#    3. Backend saves both the user message and the assistant reply.
#    4. On page reload, frontend sends its session_id to GET /session
#       and receives the full message history to re-render.
# ═══════════════════════════════════════════════════════════════════

class QueryRequest(BaseModel):
    query:        str
    session_id:   str  = ""   # empty = create new session
    bm25_top_k:   int  = 20
    rerank_top_k: int  = 5


@app.post("/query")
def query_documents(req: QueryRequest):
    """
    Main RAG query endpoint.
    - Saves user message to DB
    - Runs BM25 + rerank + Groq
    - Saves assistant reply to DB
    - Returns answer, sources, and session_id
    """
    if not DOCUMENT_STORE:
        raise HTTPException(400, "No documents uploaded yet.")
    if not req.query.strip():
        raise HTTPException(400, "Query cannot be empty.")

    # Ensure session exists
    session_id = get_or_create_session(req.session_id)

    # Set session title to first user message if not set yet
    with get_db() as conn:
        row = conn.execute(
            "SELECT title FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if row and not row["title"]:
            update_session_title(session_id, req.query)

    # Save user message
    save_message(session_id, "user", req.query)

    # RAG pipeline
    retrieved = retrieve_and_rerank(req.query, req.bm25_top_k, req.rerank_top_k)
    answer    = generate_answer(req.query, retrieved)

    # Save assistant reply (sources stored as JSON for re-rendering)
    import json
    save_message(session_id, "assistant", answer,
                 sources_json=json.dumps(retrieved))

    return {
        "answer":          answer,
        "sources":         retrieved,
        "query":           req.query,
        "session_id":      session_id,
        "chunks_searched": len(ALL_CHUNKS),
        "docs_searched":   len(DOCUMENT_STORE),
        "model":           GROQ_MODEL,
    }


@app.get("/session/{session_id}")
def get_session(session_id: str):
    """
    Load full chat history for a session.
    Called by the frontend on page reload to restore the conversation.
    """
    messages = load_session_messages(session_id)
    if not messages:
        raise HTTPException(404, "Session not found or empty.")

    # Parse sources_json back to list for each assistant message
    import json
    for msg in messages:
        if msg.get("sources_json"):
            try:
                msg["sources"] = json.loads(msg["sources_json"])
            except Exception:
                msg["sources"] = []
        else:
            msg["sources"] = []
        del msg["sources_json"]

    return {"session_id": session_id, "messages": messages}


@app.get("/sessions")
def list_sessions():
    """List all chat sessions (for a session switcher UI)."""
    return {"sessions": load_all_sessions()}


@app.delete("/session/{session_id}")
def delete_session(session_id: str):
    """Delete a session and all its messages."""
    delete_session_from_db(session_id)
    return {"message": f"Session {session_id} deleted."}