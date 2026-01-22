import streamlit as st
from typing import List
import rag_langchain  # Import your logic file
from langchain_core.documents import Document
import os

st.set_page_config(page_title="RAG Group Project", page_icon="🤖", layout="wide")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "local-model")
MAX_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "256"))
@st.cache_resource(show_spinner=True)
def get_db():
    docs = rag_langchain.load_documents()
    splitter = rag_langchain.RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    db = rag_langchain.build_or_load_vectorstore(chunks)
    return db

# Initialize the database
if "db" not in st.session_state:
    with st.spinner("Loading documents (TXT, PDF, CSV)..."):
        st.session_state.db = get_db()
if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("🤖 RAG System Demo (Group Project)")
st.caption("Supports: .txt, .pdf, and CSV (OCR).")

with st.sidebar:
    st.header("Control Panel")
    use_rag = st.toggle("Enable RAG (Retrieval)", value=True, help="Switch off to test raw LLM knowledge.")
    k = st.slider("Documents to retrieve", 1, 10, 4)
    st.divider()
    st.write(f"Docs path: `{rag_langchain.DOCS_DIR}`")

# Chat input
user_q = st.chat_input("Ask a question regarding N26...")

if user_q:
    st.session_state.messages.append({"role": "user", "content": user_q})
    with st.chat_message("user"):
        st.markdown(user_q)

    with st.chat_message("assistant"):
        # === Logic branch: Determine whether to use a RAG based on the switch. ===
        if use_rag:
            # Pattern A: Using RAG (Retrieve + Generate)
            with st.spinner("Retrieving & Thinking..."):
                answer, source_docs, reasoning = rag_langchain.rag_answer(st.session_state.db, user_q, k=k)
            
            st.markdown(answer)
            
            # Citation Requirement
            if source_docs:
                with st.expander("📚 Retrieved Sources (Citations)"):
                    for i, doc in enumerate(source_docs):
                        src = doc.metadata.get("source", "unknown")
                        page = doc.metadata.get("page", "-")
                        
                        # === Determine the type based on the suffix in the UI. ===
                        if src.lower().endswith(".pdf"):
                            type_ = "pdf"
                        elif src.lower().endswith(".csv"):
                            type_ = "csv"
                        else:
                            type_ = "text"
                        # ========================================

                        st.markdown(f"**{i+1}. {src}** (Type: {type_}, Page: {page})")
                        st.caption(doc.page_content[:200] + "...")
            if reasoning:
                with st.expander("🧐 Reasoning"):
                    st.markdown(f"Reasoning given by model:")
                    st.caption(reasoning[:200] + "...")
                        
            # Save Record
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": source_docs})
            
        else:
            # Pattern B: Pure LLM (for demonstrating a failure case)
            
            with st.spinner("Thinking (No Context)..."):
                # Directly call the generator in rag_langchain without providing a context.
                gen = rag_langchain.get_openai_client()
                prompt = f"Question: {user_q}\nAnswer:" # Simple Zero-shot prompt
                
                out = gen.chat.completions.create(model=OPENAI_MODEL,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=MAX_TOKENS,
                    temperature=0.3
                )
                raw_answer = out.choices[0].message.content
            
            st.markdown(f"**[RAG OFF] Raw LLM Answer:**\n\n{raw_answer}")
            st.warning("⚠️ This answer was generated without external knowledge.")
            st.session_state.messages.append({"role": "assistant", "content": raw_answer})