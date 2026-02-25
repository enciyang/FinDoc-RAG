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
from langchain_openai import OpenAI
# === 修改点 1: 引入本地 HuggingFace Embeddings ===
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document


DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "docs")
PERSIST_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")

def get_openai_client():
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError(
            "openai package not installed. Install with: pip install openai"
        ) from e

    return OpenAI(
        base_url=OPENAI_BASE_URL,
        api_key=OPENAI_API_KEY,
    )


# === Configuration ===
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://localhost:1234/v1")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "lm-studio")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "local-model")
MAX_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "2048"))
ENABLE_LOCAL_GENERATION = os.environ.get("ENABLE_LOCAL_GENERATION", "1") == "1"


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
    
    # === 修改点 2: 使用本地 CPU 运行 Embeddings (稳定，不依赖服务器) ===
    print("[info] Initializing embeddings (Local HuggingFace - Runs on CPU)...")
    try:
        # 下载一个小巧的模型 (all-MiniLM-L6-v2) 到本地
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Failed to load HuggingFace embeddings: {e}")
        print("Tip: Run 'pip install langchain-huggingface sentence-transformers' \n")
        raise e

    if os.path.exists(PERSIST_DIR) and os.listdir(PERSIST_DIR):
        print(f"[info] Loading existing vector store from {PERSIST_DIR}")
        db = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings,
        )
    else:
        print(f"[info] Creating new vector store in {PERSIST_DIR}")
        if not chunks:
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
        row = d.metadata.get("row", None) # For CSVs
        
        doc_type = "text"
        if src.lower().endswith(".pdf"):
            doc_type = "pdf"
        elif src.lower().endswith(".csv"):
            doc_type = "csv"

        loc_info = ""
        if page is not None: loc_info = f" (p.{page})"
        if row is not None: loc_info = f" (row {row})"
        
        header = f"Source: {src} (Type: {doc_type}{loc_info})"
        parts.append(f"{header}\n{d.page_content}")
    return "\n\n---\n\n".join(parts)


def rag_answer(db: Chroma, question: str, k: int = 4) -> Tuple[str, List[Document], str]:
    """Return (answer, source_docs, reasoning)."""

    retriever = db.as_retriever(search_kwargs={"k": k})
    source_docs = retriever.invoke(question)

    if isinstance(source_docs, Document):
        source_docs = [source_docs]

    context = format_docs(source_docs)

    if not ENABLE_LOCAL_GENERATION:
        answer_text = "Answer generation is disabled. Showing retrieved context only."
        # 返回空的 reasoning
        return answer_text, source_docs, ""

    prompt = (
        "You are an N26 Chatbot assistant that provides data based on N26's documentation. Answer the question below using the context below. Assume any question relates to N26 where applicable."
        "If an answer is found, format the answer correctly using natural language and be thorough, referencing examples from the provided context.\n\n"
        "You are free to general purpose information regarding N26, including that you are a chatbot and your purpose is to provide useful information.\n\n"
        "If the answer is not in the context and cannot be inferred from this prompt, say: 'I don't know based on the provided documents.'\n\n"
        "If the the question is not relevant, say: 'I'm not sure that's on topic.'\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n\n"
        "ANSWER:"
    )

    reasoning = ""
    try:
        client = get_openai_client()
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=MAX_TOKENS,
            temperature=0.0,
        )
        answer_text = response.choices[0].message.content.strip()
        
        # --- 修复部分：安全获取 reasoning ---
        try:
            reasoning = getattr(response.choices[0].message, 'reasoning', '') or ""
        except Exception:
            reasoning = ""
        # -----------------------------------

        if not answer_text:
            answer_text = "I don't know based on the provided documents."
            
    except Exception as e:
        answer_text = f"[warn] Local generation failed: {e}"

    return answer_text, source_docs, reasoning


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
        
        # --- 修复部分：正确接收 3 个返回值 ---
        answer, sources, debug_reasoning = rag_answer(db, q, k=4)
        # -----------------------------------

        print(f"\n🤖 Answer:\n{answer}\n")
        
        if debug_reasoning:
            print(f"🤔 Reasoning:\n{debug_reasoning}\n")

        if sources:
            print("📚 Top retrieved sources:")
            for i, d in enumerate(sources[:4], 1):
                src = os.path.basename(d.metadata.get("source", "unknown"))
                preview = (d.page_content or "").replace("\n", " ")
                print(f"  {i}. {src} | {preview[:100]}...")
            print()


if __name__ == "__main__":
    main()