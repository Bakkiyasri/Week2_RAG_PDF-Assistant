import os
import pickle
from pathlib import Path
from typing import Any, Dict, List

import faiss
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pydantic import BaseModel
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

# ------------------------------------------------------------------
# 1. Load secret settings from the .env file
# ------------------------------------------------------------------
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

if not OPENAI_API_KEY or OPENAI_API_KEY == "paste_your_actual_openai_key_here":
    raise RuntimeError(
        "Missing OPENAI_API_KEY. Please add your real key to the .env file."
    )

client = OpenAI(api_key=OPENAI_API_KEY)

# ------------------------------------------------------------------
# 2. Where we save uploaded PDFs and search indexes on disk
# ------------------------------------------------------------------
DATA_DIR = Path("data")
DATA_DIR.mkdir(parents=True, exist_ok=True)
INDEX_FILE = DATA_DIR / "faiss.index"
CHUNKS_FILE = DATA_DIR / "chunks.pkl"

# ------------------------------------------------------------------
# 3. Initialize FastAPI app and the Reranker model
# ------------------------------------------------------------------
app = FastAPI(title="PDF Hybrid RAG API", version="1.0.0")

# Small, fast, high-accuracy reranker model (runs locally for free)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# In-memory store (also saved to disk so restarts keep your PDF)
chunks: List[Dict[str, Any]] = []
faiss_index = None
bm25_index = None


# ------------------------------------------------------------------
# 4. Helper functions
# ------------------------------------------------------------------
def get_embeddings(texts: List[str]) -> np.ndarray:
    """Ask OpenAI to convert a list of text chunks into float32 vectors for FAISS."""
    response = client.embeddings.create(model=EMBED_MODEL, input=texts)
    vectors = [item.embedding for item in response.data]
    return np.ascontiguousarray(vectors, dtype="float32")


def build_bm25(chunk_list: List[Dict[str, Any]]) -> BM25Okapi:
    """Build a keyword-search index (BM25) from all text chunks."""
    tokenized_corpus = [c["text"].lower().split() for c in chunk_list]
    return BM25Okapi(tokenized_corpus)


def save_state() -> None:
    """Save the FAISS vector index and text chunks to disk."""
    if faiss_index is not None:
        faiss.write_index(faiss_index, str(INDEX_FILE))
    with open(CHUNKS_FILE, "wb") as f:
        pickle.dump(chunks, f)


def load_state() -> None:
    """Reload previously indexed PDF data when the server starts."""
    global chunks, faiss_index, bm25_index
    if INDEX_FILE.exists() and CHUNKS_FILE.exists():
        faiss_index = faiss.read_index(str(INDEX_FILE))
        with open(CHUNKS_FILE, "rb") as f:
            chunks = pickle.load(f)
        if chunks:
            bm25_index = build_bm25(chunks)


# Load any existing index at startup
load_state()


def hybrid_retrieve_and_rerank(
    question: str, top_k_each: int = 8, final_k: int = 4
) -> List[Dict[str, Any]]:
    """
    Step A: Find best matches using keyword search (BM25).
    Step B: Find best matches using meaning search (FAISS).
    Step C: Combine & remove duplicates.
    Step D: Rerank with CrossEncoder so only the truly relevant chunks remain.
    """
    candidate_indices = set()

    # Step A: BM25 keyword search (pure Python sorting)
    if bm25_index is not None and chunks:
        bm25_scores = bm25_index.get_scores(question.lower().split())
        top_bm25 = sorted(
            range(len(bm25_scores)),
            key=lambda i: bm25_scores[i],
            reverse=True,
        )[:top_k_each]
        candidate_indices.update(top_bm25)

    # Step B: FAISS vector (meaning) search
    if faiss_index is not None and chunks:
        q_vec = get_embeddings([question])
        _, top_faiss = faiss_index.search(q_vec, min(top_k_each, len(chunks)))
        candidate_indices.update(int(i) for i in top_faiss[0] if i != -1)

    if not candidate_indices:
        return []

    candidates = [chunks[i] for i in candidate_indices]

    # Step D: Rerank every candidate pair [question, chunk_text]
    pairs = [[question, c["text"]] for c in candidates]
    rerank_scores = reranker.predict(pairs)

    ranked = sorted(
        zip(candidates, rerank_scores),
        key=lambda x: x[1],
        reverse=True,
    )

    return [
        {**item, "score": round(float(score), 4)}
        for item, score in ranked[:final_k]
    ]


# ------------------------------------------------------------------
# 5. Request / Response schemas
# ------------------------------------------------------------------
class AskRequest(BaseModel):
    question: str


# ------------------------------------------------------------------
# 6. API Endpoints
# ------------------------------------------------------------------
@app.get("/")
def root():
    """Landing check so visiting / does not return 404."""
    return {
        "message": "PDF Hybrid RAG API is running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check():
    """Quick check to verify the backend is running."""
    return {
        "status": "ok",
        "chunks_indexed": len(chunks),
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """Upload a PDF, split it into chunks, and index it for BM25 + FAISS."""
    global chunks, faiss_index, bm25_index

    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    # Save uploaded PDF locally
    pdf_path = DATA_DIR / file.filename
    contents = await file.read()
    with open(pdf_path, "wb") as f:
        f.write(contents)

    # Read PDF page by page
    reader = PdfReader(str(pdf_path))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,    # Characters per chunk
        chunk_overlap=200,  # Overlap so sentences aren't cut in half
    )

    new_chunks: List[Dict[str, Any]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        for piece in splitter.split_text(text):
            new_chunks.append(
                {
                    "text": piece,
                    "source": file.filename,
                    "page": page_num,
                }
            )

    if not new_chunks:
        raise HTTPException(
            status_code=400, detail="No readable text found in this PDF."
        )

    # Create vector embeddings and store them in FAISS
    texts = [c["text"] for c in new_chunks]
    embeddings = get_embeddings(texts)
    
    #----------------------------------------------------
    # Single PDF Accumulation
    #---------------------------------------------------

    # dimension = embeddings.shape[1]
    # faiss_index = faiss.IndexFlatL2(dimension)
    # faiss_index.add(embeddings)

    # # Store chunks and build BM25 keyword index
    # chunks = new_chunks
    # bm25_index = build_bm25(chunks)
    # save_state()
    
    #----------------------------------------------------
    # Multi PDF Accumulation
    #---------------------------------------------------
    
    if faiss_index is None:
        dimension = embeddings.shape[1]
        faiss_index = faiss.IndexFlatL2(dimension)

    faiss_index.add(embeddings)
    chunks.extend(new_chunks)
    bm25_index = build_bm25(chunks)
    save_state()

    return {
        "message": f"Successfully indexed {file.filename}",
        "pages": len(reader.pages),
        "chunks_created": len(chunks),
    }

@app.post("/clear")
def clear_index():
    """Remove all indexed chunks, FAISS index, and BM25 index."""
    global chunks, faiss_index, bm25_index
    chunks = []
    faiss_index = None
    bm25_index = None
    for path in (INDEX_FILE, CHUNKS_FILE):
        if path.exists():
            path.unlink()
    return {"message": "Index cleared."}

@app.post("/ask")
def ask_question(payload: AskRequest):
    """Answer a question using Hybrid RAG (BM25 + FAISS + Rerank + OpenAI)."""
    if not chunks or faiss_index is None:
        raise HTTPException(status_code=400, detail="Please upload a PDF first.")

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Retrieve and rerank the best context chunks
    top_chunks = hybrid_retrieve_and_rerank(question, top_k_each=8, final_k=4)

    # Format context with source & page numbers for accurate citations
    context_blocks = [
        f"[{c['source']} | Page {c['page']}]\n{c['text']}"
        for c in top_chunks
    ]
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a precise document assistant. Answer the user's question using ONLY "
        "the provided PDF context below. Always cite the page number(s) like (Page 3). "
        "If the answer is not in the context, reply: "
        "'I could not find this information in the uploaded PDF.'"
    )

    completion = client.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0.0,  # 0.0 keeps answers factual and consistent
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"Context:\n{context_text}\n\nQuestion: {question}",
            },
        ],
    )

    answer = completion.choices[0].message.content

    return {
        "answer": answer,
        "sources": [
            {
                "source": c["source"],
                "page": c["page"],
                "score": c["score"],
                "snippet": c["text"][:200] + "...",
            }
            for c in top_chunks
        ],
    }