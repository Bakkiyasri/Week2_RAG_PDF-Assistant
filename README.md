# PDF Hybrid RAG Assistant

A Dockerized question-answering web app that lets you upload one or more PDF files and ask questions grounded in their contents—combining **keyword search**, **meaning-based (semantic) search**, and **AI reranking** so answers stay accurate and cite their source pages.

---

## Layman's Overview: What Is This App?

Think of this app like a **smart research librarian for your PDFs**:

* A normal chatbot answers from its general training memory and can guess or invent details.
* This app reads **your uploaded PDFs**, chops them into manageable passa`ges, indexes them in two complementary ways, picks the best passages for your question, and asks OpenAI to write an answer **only from those passages** (with page citations).
* Everything runs locally in **Docker containers**, keeping your API keys out of Git and your indexed data safely in a persistent folder.

---

## System Architecture & Flowchart

```mermaid
flowchart LR
    User["User (Browser :8501)"] --> UI["Streamlit Frontend (app.py)"]
    UI -->|"POST /upload, /ask, /clear, GET /health"| API["FastAPI Backend (main.py :8000)"]

    subgraph Retrieval["Hybrid Retrieval + Rerank"]
        API --> BM25["BM25 Keyword Index"]
        API --> FAISS["FAISS Vector Index"]
        BM25 --> Pool["Candidate Chunks"]
        FAISS --> Pool
        Pool --> CE["CrossEncoder Reranker (MS-MARCO MiniLM)"]
    end

    CE -->|"Top-K Grounded Chunks"| LLM["OpenAI Chat API"]
    LLM -->|"Answer + Citations"| API --> UI --> User

    API <-->|"Persist PDFs, faiss.index, chunks.pkl"| Data[("./backend/data Volume")]
    Env[(".env (OPENAI_API_KEY)")] -.->|"Injected at runtime"| API
```

---

## End-to-End Workflows

### 1. Indexing Workflow (Upload & Build Search Indexes)
1. You select a PDF in the Streamlit sidebar and click **Index PDF**.
2. Streamlit sends the file to FastAPI (`POST /upload`).
3. FastAPI saves the PDF under `backend/data/`, extracts text page-by-page, and splits it into overlapping chunks.
4. OpenAI generates vector embeddings for the new chunks.
5. **Append / Multi-PDF logic:** Existing chunks and FAISS vectors are preserved; new chunks are appended (`chunks.extend`, `faiss_index.add`), the BM25 keyword index is rebuilt across the full corpus, and the state is saved to disk (`faiss.index` and `chunks.pkl`).
6. If you want a fresh start on a new topic, `POST /clear` resets memory and deletes the saved index files.

### 2. Question-Answering Workflow (Hybrid Retrieval + Reranking)
1. You type a question in the chat box (`POST /ask`).
2. **Keyword leg (BM25):** Finds chunks matching exact words/terms (great for codes, names, or exact phrases).
3. **Semantic leg (FAISS):** Finds chunks matching the *meaning* of your question (great for paraphrases).
4. **Candidate merge:** Combines results from both searches into a candidate pool.
5. **Reranking (CrossEncoder):** Scores each `(question, chunk)` pair together using a local MS-MARCO MiniLM model to promote the most relevant passages.
6. **Grounded generation:** Sends only the top reranked chunks to OpenAI with instructions to answer from them and refuse/abstain if the answer isn't in the PDFs, returning both the answer and **Sources & Citations**.

### 3. Container & Git Safety Workflow
1. `.env` holds `OPENAI_API_KEY` locally and is passed via `env_file` in `docker-compose.yml` (never baked into images).
2. `./backend/data:/app/data` mounts your index files outside the container so restarts keep your indexed library.
3. `.gitignore` excludes `.env`, virtual environments (`.venv312/`), caches, uploaded PDFs, and generated `*.index` / `*.pkl` artifacts before pushing to `main`.

---

## Core Logic & Design Choices

* **Why Hybrid (BM25 + FAISS)?** Vector search alone can miss exact acronyms or IDs; keyword search alone misses rephrased questions. Merging both raises recall.
* **Why CrossEncoder Reranking?** Initial retrieval is fast but approximate. A cross-encoder reads the query and passage side-by-side for higher precision before calling the LLM.
* **Append vs. Overwrite:** Lets you build a multi-document knowledge base across PDFs without wiping prior uploads (watch out for duplicate uploads, which can crowd top results).
* **Strict Grounding & Empty-Index Guard:** `/ask` rejects queries when no chunks are indexed (`400`) and relies on retrieved context rather than guessing—so very short queries (like a single word) or definitions absent from the PDF may abstain.

---

## Tools, Technologies & Packages

| Layer | Tools / Technologies | Typical Packages |
| :--- | :--- | :--- |
| **Frontend UI** | Streamlit chat & upload interface | `streamlit`, `requests` |
| **Backend API** | FastAPI + Uvicorn ASGI server | `fastapi`, `uvicorn`, `pydantic`, `python-multipart` |
| **LLM & Embeddings** | OpenAI API (chat + embedding models) | `openai`, `python-dotenv` |
| **PDF Parsing** | Page-level text extraction & chunking | `pypdf` (or `pymupdf`) |
| **Hybrid Search** | Lexical BM25 + Dense FAISS + CrossEncoder | `rank-bm25`, `faiss-cpu`, `sentence-transformers`, `torch`, `numpy` |
| **Packaging & Ops** | Docker, Docker Compose, Git / GitHub, PowerShell | `Dockerfile`s, `docker-compose.yml`, `.gitignore` |

---

## Quick Start (Docker Compose)

1. Create a `.env` file in the project root with your key (do **not** commit it):
   ```env
   OPENAI_API_KEY=your_key_here
   OPENAI_CHAT_MODEL=gpt-4o-mini
   OPENAI_EMBED_MODEL=text-embedding-3-small
   ```
2. Start both services:
   ```powershell
   docker compose up --build -d
   docker compose ps
   ```
3. Open `http://localhost:8501`, upload a PDF, click **Index PDF**, and start asking questions.
4. Stop containers when finished:
   ```powershell
   docker compose down
   ```