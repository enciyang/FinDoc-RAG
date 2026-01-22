"""LangChain RAG pipeline (Presentation Ready).

What it does:
1) Loads documents from ../docs (TXT, PDF, CSV)
2) Splits into chunks
3) Builds/loads a Chroma vector store (Persistent)
4) Runs retrieval + local (free) answer generation + prints sources/previews

Run:
  cd python-runner
  python rag_langchain.py
"""

from __future__ import annotations

import os
import glob
from typing import List, Tuple

# LangChain Imports
from langchain_community.document_loaders import TextLoader, PyPDFLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document


DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs")
PERSIST_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")

# --- Local (free) answer generation config ---
LOCAL_LLM_MODEL = os.environ.get("LOCAL_LLM_MODEL", "google/flan-t5-small")
ENABLE_LOCAL_GENERATION = os.environ.get("ENABLE_LOCAL_GENERATION", "1") == "1"
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "256"))


def load_documents() -> List[Document]:
    """Load 3 doc types: TXT, PDF, and CSV (structured data)."""
    
    docs = []
    print(f"[info] Loading documents from: {DOCS_DIR}")

    # 1. TXT (Web Scraped Content)
    txt_paths = sorted(glob.glob(os.path.join(DOCS_DIR, "*.txt")))
    for p in txt_paths:
        try:
            docs.extend(TextLoader(p, encoding="utf-8").load())
        except Exception as e:
            print(f"[warn] Failed to load TXT {p}: {e}")

    # 2. PDF (Manuals/Contracts)
    pdf_paths = sorted(glob.glob(os.path.join(DOCS_DIR, "*.pdf")))
    for p in pdf_paths:
        try:
            docs.extend(PyPDFLoader(p).load())
        except Exception as e:
            print(f"[warn] Failed to load PDF {p}: {e}")

    # 3. CSV (Structured Data - e.g. Fees table)
    csv_paths = sorted(glob.glob(os.path.join(DOCS_DIR, "*.csv")))
    for p in csv_paths:
        try:
            docs.extend(CSVLoader(p).load())
        except Exception as e:
            print(f"[warn] Failed to load CSV {p}: {e}")

    if not docs:
        print("[error] No documents found! Please check hasans-wet-dreams/docs/")
    else:
        print(f"[info] Loaded {len(docs)} document chunks/files total.")

    return docs


def build_or_load_vectorstore(chunks: List[Document]) -> Chroma:
    """Builds or loads a persistent Chroma vector store."""
    
    # Initialize Embedding Model (Local, no API key)
    print("[info] Initializing embeddings (sentence-transformers)...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # If already persisted, Chroma will load existing index
    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        print(f"[info] Loading existing vector store from {PERSIST_DIR}")
        db = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings,
        )
    else:
        print(f"[info] Creating new vector store in {PERSIST_DIR}")
        if not chunks:
            # Prevent crash if chunks is empty, but warn user
            print("[warn] No chunks to index. Returning empty DB structure.")
            db = Chroma(
                embedding_function=embeddings,
                persist_directory=PERSIST_DIR
            )
        else:
            db = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings,
                persist_directory=PERSIST_DIR,
            )

    return db


def format_docs(docs: List[Document]) -> str:
    """Format retrieved docs into a single context string."""
    parts = []
    for d in docs:
        src = os.path.basename(d.metadata.get("source", "unknown"))
        page = d.metadata.get("page", None)
        row = d.metadata.get("row", None) # For CSV
        
        # 🟢 Automatically infer file type
        doc_type = "text"
        if src.lower().endswith(".pdf"):
            doc_type = "pdf"
        elif src.lower().endswith(".csv"):
            doc_type = "csv"

        loc_info = ""
        if page is not None: loc_info = f" (p.{page})"
        if row is not None: loc_info = f" (row {row})"
        
        # 🟢 In Header, show correct Type
        header = f"Source: {src} (Type: {doc_type}{loc_info})"
        parts.append(f"{header}\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


# Helper: Lazy-load local generator
_GENERATOR = None

def get_local_generator():
    """Lazy-load a small local text2text model for answer generation."""
    global _GENERATOR
    if _GENERATOR is not None:
        return _GENERATOR

    print(f"[info] Loading local LLM: {LOCAL_LLM_MODEL}...")
    try:
        from transformers import pipeline
    except Exception as e:
        raise RuntimeError(
            "transformers is not available. Install it with: pip install transformers"
        ) from e

    # Use text2text-generation for FLAN-T5 style models
    _GENERATOR = pipeline(
        "text2text-generation",
        model=LOCAL_LLM_MODEL,
        # device=0 if you have a GPU, else -1 for CPU
        device=-1, 
    )
    return _GENERATOR


def rag_answer(db: Chroma, question: str, k: int = 4) -> Tuple[str, List[Document]]:
    """Return (answer, source_docs)."""

    # A) Retrieve top-k chunks
    retriever = db.as_retriever(search_kwargs={"k": k})
    source_docs = retriever.invoke(question)

    # Some retrievers return a single Document; normalize to a list
    if isinstance(source_docs, Document):
        source_docs = [source_docs]

    # B) Build context string
    context = format_docs(source_docs)

    # If user disables generation, return context-only mode
    if not ENABLE_LOCAL_GENERATION:
        answer_text = "Answer generation is disabled. Showing retrieved context only."
        return answer_text, source_docs

    # C) Local answer generation
    prompt = (
        "You are a helpful assistant. Answer the QUESTION using only the CONTEXT below. "
        "If the answer is not in the context, say: 'I don't know based on the provided documents.'\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )

    try:
        gen = get_local_generator()
        # flan-t5 specific params
        out = gen(prompt, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        answer_text = (out[0].get("generated_text") or "").strip()
        if not answer_text:
            answer_text = "I don't know based on the provided documents."
    except Exception as e:
        answer_text = f"[warn] Local generation failed: {e}"

    return answer_text, source_docs


def main() -> None:
    # Debug: confirm which file is actually running
    print(f"[debug] running: {__file__}")

    # 1. Load
    docs = load_documents()

    # 2. Split
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    print(f"[info] Split into {len(chunks)} chunks.")

    # 3. Vector Store
    try:
        db = build_or_load_vectorstore(chunks)
    except Exception as e:
        print(f"[error] Failed to initialize Vector Store: {e}")
        return

    print("\n✅ RAG System Ready. Ask a question (type 'exit' to quit).\n")

    while True:
        try:
            q = input("> ").strip()
        except EOFError:
            break
            
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        print("Thinking...")
        answer, sources = rag_answer(db, q, k=4)
        print(f"\n🤖 Answer:\n{answer}\n")

        if sources:
            print("📚 Top retrieved sources:")
            for i, d in enumerate(sources[:4], 1):
                src = os.path.basename(d.metadata.get("source", "unknown"))
                preview = (d.page_content or "").replace("\n", " ")
                print(f"  {i}. {src} | {preview[:100]}...")
            print()


if __name__ == "__main__":
    main()