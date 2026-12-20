import os
import requests
import streamlit as st

# ------------------------------------------------------------------
# 1. Where the backend API lives
# ------------------------------------------------------------------
# Inside Docker Compose, containers talk using the service name "backend".
# When running directly on your PC outside Docker, it uses localhost:8000.
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

# ------------------------------------------------------------------
# 2. Page setup & chat memory
# ------------------------------------------------------------------
st.set_page_config(page_title="PDF Pulse", layout="wide")
st.title("PDF Pulse")
st.caption("Upload PDF(s) in the left sidebar, index it, and ask questions.")

# Keep previous questions and answers on screen when Streamlit refreshes
if "messages" not in st.session_state:
    st.session_state.messages = []

# ------------------------------------------------------------------
# 3. Left Sidebar: PDF upload + Backend health check
# ------------------------------------------------------------------
with st.sidebar:
    st.header("1. Upload PDF")
    uploaded_file = st.file_uploader("Choose a PDF file", type=["pdf"])

    if st.button("Index PDF", disabled=uploaded_file is None):
        # Package the PDF bytes and send them to FastAPI's /upload endpoint
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                "application/pdf",
            )
        }
        with st.spinner("Reading pages, splitting text, and building indexes..."):
            try:
                response = requests.post(
                    f"{BACKEND_URL}/upload",
                    files=files,
                    timeout=300,
                )
                response.raise_for_status()
                data = response.json()
                st.success(
                    f"Indexed **{uploaded_file.name}** "
                    f"({data.get('pages', '?')} pages, "
                    f"{data.get('chunks_created', '?')} chunks)"
                )
            except requests.RequestException as exc:
                st.error(f"Upload failed: {exc}")

    st.divider()
    st.header("2. Backend Status")
    try:
        health = requests.get(f"{BACKEND_URL}/health", timeout=5).json()
        st.write(f"Status: `{health.get('status', 'unknown')}`")
        st.write(f"Chunks indexed: `{health.get('chunks_indexed', 0)}`")
    except requests.RequestException:
        st.warning("Backend not reachable yet.")

# ------------------------------------------------------------------
# 4. Main Area: Q&A Chat
# ------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources & Citations"):
                for src in msg["sources"]:
                    st.markdown(
                        f"- **{src['source']}** (Page {src['page']}, "
                        f"score `{src['score']}`): {src['snippet']}"
                    )

prompt = st.chat_input("Ask a question about your uploaded PDF...")
if prompt:
    # Show the user's question right away
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Ask FastAPI's /ask endpoint for a grounded answer
    with st.chat_message("assistant"):
        with st.spinner("Searching BM25 + FAISS, reranking, and drafting answer..."):
            try:
                response = requests.post(
                    f"{BACKEND_URL}/ask",
                    json={"question": prompt},
                    timeout=120,
                )
                response.raise_for_status()
                data = response.json()
                answer = data.get("answer", "")
                sources = data.get("sources", [])

                st.markdown(answer)
                if sources:
                    with st.expander("Sources & Citations"):
                        for src in sources:
                            st.markdown(
                                f"- **{src['source']}** (Page {src['page']}, "
                                f"score `{src['score']}`): {src['snippet']}"
                            )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )
            except requests.RequestException as exc:
                error_msg = f"Request failed: {exc}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )